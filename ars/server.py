from __future__ import annotations

import argparse
import audioop
import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
import traceback
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from ars.compat import patch_funasr_checkpoint_loader, patch_importlib_metadata
from ars.meeting_summary import MeetingSummaryClient, SummaryConfig
from ars.text_corrector import TextCorrector, merge_transcript


patch_importlib_metadata()

DEFAULT_MODEL_DIR = Path("FunAudioLLM") / "Fun-ASR-Nano-2512"
STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width

    def bytes_for_seconds(self, seconds: float) -> int:
        frame_size = self.channels * self.sample_width
        raw_size = int(self.bytes_per_second * seconds)
        return max(frame_size, raw_size - (raw_size % frame_size))

    def validate(self) -> None:
        if self.sample_rate != 16000:
            raise ValueError("Only 16000 Hz audio is supported by the bundled model.")
        if self.channels != 1:
            raise ValueError("Only mono audio is supported.")
        if self.sample_width != 2:
            raise ValueError("Only signed 16-bit PCM audio is supported.")


@dataclass(frozen=True)
class AudioJob:
    seq: int
    audio: bytes
    fmt: AudioFormat
    language: str | None
    start_seconds: float
    end_seconds: float
    speaker: str | None
    is_final: bool
    queued_at: float


@dataclass(frozen=True)
class RecognitionSegment:
    speaker: str | None
    raw_text: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class RecognitionResult:
    raw_text: str
    segments: list[RecognitionSegment]


@dataclass(frozen=True)
class CaptionSegment:
    id: int | str
    speaker: str | None
    text: str
    raw_text: str
    start_seconds: float
    end_seconds: float


@dataclass
class SessionTranscript:
    transcript: str = ""
    segments: list[CaptionSegment] = field(default_factory=list)


class FunASRRecognizer:
    def __init__(
        self,
        model_dir: Path,
        device: str,
        language: str | None,
        itn: bool,
        hotwords: list[str],
        batch_size: int,
        vad_model: str | None,
        vad_max_segment_ms: int,
        punc_model: str | None,
        spk_model: str | None,
        preset_speakers: int | None,
        remote_code: Path | None,
    ) -> None:
        self.model_dir = model_dir
        self.device = device
        self.language = language
        self.itn = itn
        self.hotwords = hotwords
        self.batch_size = batch_size
        self.vad_model = vad_model
        self.vad_max_segment_ms = vad_max_segment_ms
        self.punc_model = punc_model
        self.spk_model = spk_model
        self.preset_speakers = preset_speakers
        self.remote_code = remote_code
        self.model: Any | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        patch_importlib_metadata()
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: funasr. Install funasr and torch before starting the server."
            ) from exc

        patch_funasr_checkpoint_loader()

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        requested_device = self._resolve_device(self.device)
        load_device = "cpu" if requested_device.startswith("cuda") else requested_device
        model_kwargs: dict[str, Any] = {
            "model": str(self.model_dir),
            "disable_update": True,
            "device": load_device,
        }

        remote_code = self._resolve_remote_code()
        if remote_code is not None:
            model_kwargs["trust_remote_code"] = True
            model_kwargs["remote_code"] = str(remote_code)

        if self.vad_model:
            model_kwargs["vad_model"] = self.vad_model
            model_kwargs["vad_kwargs"] = {"max_single_segment_time": self.vad_max_segment_ms}
        if self.punc_model:
            model_kwargs["punc_model"] = self.punc_model
        if self.spk_model:
            model_kwargs["spk_model"] = self.spk_model
            model_kwargs["spk_mode"] = "vad_segment"

        print(f"Loading FunASR model from {self.model_dir} on {load_device} ...")
        with prepend_sys_path(self.model_dir):
            self.model = AutoModel(**model_kwargs)
        if requested_device != load_device:
            self.move_to_device()
        print("FunASR model loaded.")

    def transcribe_pcm(
        self,
        audio: bytes,
        fmt: AudioFormat,
        language: str | None = None,
        diarize: bool = False,
    ) -> RecognitionResult:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        wav_path = self._write_temp_wav(audio, fmt)
        try:
            generate_kwargs: dict[str, Any] = {"itn": self.itn}
            active_language = language if language is not None else self.language
            if active_language:
                generate_kwargs["language"] = active_language
            if self.hotwords:
                generate_kwargs["hotwords"] = self.hotwords
            if diarize and self.preset_speakers:
                generate_kwargs["preset_spk_num"] = self.preset_speakers

            with self._lock:
                try:
                    result = self._run_inference(wav_path, generate_kwargs, diarize)
                except TypeError as exc:
                    if "unexpected keyword" not in str(exc):
                        raise
                    result = self._run_inference(wav_path, {}, diarize)
            return build_recognition_result(result)
        finally:
            try:
                os.unlink(wav_path)
            except FileNotFoundError:
                pass

    def _run_inference(self, wav_path: str, generate_kwargs: dict[str, Any], diarize: bool) -> Any:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        kwargs: dict[str, Any] = {
            "input": [wav_path],
            "cache": {},
            "batch_size": self.batch_size,
            **generate_kwargs,
        }
        if diarize:
            return self.model.generate(**kwargs)
        return self.model.inference(**kwargs)

    def _write_temp_wav(self, audio: bytes, fmt: AudioFormat) -> str:
        fd, wav_path = tempfile.mkstemp(prefix="funasr_ws_", suffix=".wav")
        os.close(fd)
        with wave.open(wav_path, "wb") as wav_file:
            wav_file.setnchannels(fmt.channels)
            wav_file.setsampwidth(fmt.sample_width)
            wav_file.setframerate(fmt.sample_rate)
            wav_file.writeframes(audio)
        return wav_path

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _resolve_remote_code(self) -> Path | None:
        candidates: list[Path] = []
        if self.remote_code is not None:
            candidates.append(self.remote_code)
        candidates.extend([Path("model.py"), self.model_dir / "model.py"])

        for candidate in candidates:
            candidate = candidate.expanduser().resolve()
            if candidate.exists():
                return candidate
        return None

    def move_to_device(self) -> None:
        if self.model is None:
            return

        target_device = self._resolve_device(self.device)
        if target_device == "cpu":
            return

        print(f"Moving FunASR model components to {target_device} ...")
        for attr_name in ("model", "vad_model", "punc_model", "spk_model", "cb_model"):
            self._move_model_component(attr_name, target_device)
        self._set_funasr_device(target_device)
        print(f"FunASR model components moved to {target_device}.")

    def _move_model_component(self, attr_name: str, target_device: str) -> None:
        if self.model is None:
            return

        component = getattr(self.model, attr_name, None)
        if component is not None and hasattr(component, "to"):
            component.to(target_device)
            if hasattr(component, "eval"):
                component.eval()

    def _set_funasr_device(self, target_device: str) -> None:
        if self.model is None:
            return

        for attr_name in ("kwargs", "vad_kwargs", "punc_kwargs", "spk_kwargs"):
            config = getattr(self.model, attr_name, None)
            if isinstance(config, dict) and "device" in config:
                config["device"] = target_device

        base_kwargs_map = getattr(self.model, "_base_kwargs_map", None)
        if isinstance(base_kwargs_map, dict):
            for config in base_kwargs_map.values():
                if isinstance(config, dict) and "device" in config:
                    config["device"] = target_device


class prepend_sys_path:
    def __init__(self, path: Path) -> None:
        self.path = str(path.expanduser().resolve())
        self.inserted = False

    def __enter__(self) -> None:
        if self.path not in sys.path:
            sys.path.insert(0, self.path)
            self.inserted = True

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.inserted:
            try:
                sys.path.remove(self.path)
            except ValueError:
                pass


def extract_text(result: Any) -> str:
    texts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            text = value.get("text")
            if text is not None:
                texts.append(str(text))
                return
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(result)
    return " ".join(text.strip() for text in texts if text and str(text).strip()).strip()


def build_recognition_result(result: Any) -> RecognitionResult:
    raw_segments = extract_sentence_segments(result)
    raw_text = extract_text(result)
    if not raw_text:
        raw_text = merge_segment_texts([segment.raw_text for segment in raw_segments])
    return RecognitionResult(raw_text=raw_text, segments=raw_segments)


def extract_sentence_segments(result: Any) -> list[RecognitionSegment]:
    sentence_info = find_sentence_info(result)
    if not sentence_info:
        return []

    segments: list[RecognitionSegment] = []
    for item in sentence_info:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text") or item.get("sentence") or "").strip()
        start_seconds = milliseconds_to_seconds(item.get("start"))
        end_seconds = milliseconds_to_seconds(item.get("end"))
        if end_seconds <= start_seconds:
            end_seconds = start_seconds
        segments.append(
            RecognitionSegment(
                speaker=normalize_speaker_label(item.get("spk")),
                raw_text=raw_text,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        )
    return segments


def find_sentence_info(value: Any) -> list[Any]:
    if isinstance(value, dict):
        sentence_info = value.get("sentence_info")
        if isinstance(sentence_info, list):
            return sentence_info
        for child in value.values():
            found = find_sentence_info(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_sentence_info(child)
            if found:
                return found
    return []


def milliseconds_to_seconds(value: Any) -> float:
    try:
        return max(0.0, float(value) / 1000.0)
    except (TypeError, ValueError):
        return 0.0


def normalize_speaker_label(value: Any, fallback: str | None = None) -> str | None:
    if value is None:
        return fallback

    label = str(value).strip()
    if not label:
        return fallback
    if label.upper().startswith("S"):
        return label.upper()
    try:
        return f"S{int(label) + 1}"
    except ValueError:
        return label


def merge_segment_texts(texts: list[str]) -> str:
    merged = ""
    for text in texts:
        merged = merge_transcript(merged, text)
    return merged


def rms_dbfs(audio: bytes, sample_width: int) -> float:
    if not audio:
        return -120.0
    rms = audioop.rms(audio, sample_width)
    if rms <= 0:
        return -120.0
    full_scale = float(1 << (8 * sample_width - 1))
    return 20.0 * math.log10(rms / full_scale)


def find_silence_split(
    audio: bytearray,
    fmt: AudioFormat,
    min_bytes: int,
    max_bytes: int,
    silence_bytes: int,
    silence_dbfs: float,
) -> int | None:
    if len(audio) < min_bytes:
        return None

    frame_bytes = fmt.bytes_for_seconds(0.02)
    search_limit = min(len(audio), max_bytes)
    silent_run_start: int | None = None
    last_silence_split: int | None = None

    for start in range(0, search_limit - frame_bytes + 1, frame_bytes):
        end = start + frame_bytes
        is_silent = rms_dbfs(bytes(audio[start:end]), fmt.sample_width) <= silence_dbfs
        if is_silent:
            if silent_run_start is None:
                silent_run_start = start
            if end - silent_run_start >= silence_bytes and end >= min_bytes:
                last_silence_split = end
                if len(audio) < max_bytes:
                    return end
        else:
            silent_run_start = None

    if len(audio) >= max_bytes:
        return last_silence_split or max_bytes
    return None


async def send_json(websocket: WebSocket, payload: dict[str, Any]) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


def parse_audio_format(message: dict[str, Any], base: AudioFormat) -> AudioFormat:
    fmt = AudioFormat(
        sample_rate=int(message.get("sample_rate", base.sample_rate)),
        channels=int(message.get("channels", base.channels)),
        sample_width=int(message.get("sample_width", message.get("sample_width_bytes", base.sample_width))),
    )
    fmt.validate()
    return fmt


def normalize_language(value: Any) -> str | None:
    if value is None:
        return None

    language = str(value).strip().lower()
    if not language or language == "auto":
        return None
    if language in {"zh", "cn", "zh-cn", "chinese", "mandarin", "中文", "汉语", "普通话"}:
        return "中文"
    if language in {"en", "en-us", "en-gb", "english", "英文", "英语"}:
        return "英文"
    raise ValueError("Only Chinese and English are supported. Use language=auto, zh, or en.")


async def handle_client(websocket: WebSocket, recognizer: FunASRRecognizer, args: argparse.Namespace) -> None:
    await websocket.accept()
    fmt = AudioFormat()
    fmt.validate()
    language = normalize_language(args.language)
    segment_bytes = fmt.bytes_for_seconds(args.segment_seconds)
    min_segment_bytes = fmt.bytes_for_seconds(args.min_segment_seconds)
    max_segment_bytes = fmt.bytes_for_seconds(args.max_segment_seconds)
    silence_bytes = fmt.bytes_for_seconds(args.silence_ms / 1000)
    max_buffer_bytes = fmt.bytes_for_seconds(args.max_buffer_seconds)
    buffer = bytearray()
    session_audio = bytearray()
    buffer_start_seconds = 0.0
    seq = 0
    queue: asyncio.Queue[AudioJob | None] = asyncio.Queue(maxsize=args.queue_size)
    corrector = TextCorrector.from_sources(
        args.correction,
        args.corrections_file,
        inline_filler_words=args.filler_word,
        filler_words_file=args.filler_words_file,
        filter_fillers=not args.no_filter_fillers,
    )
    session_transcript = SessionTranscript()
    summary_client = MeetingSummaryClient(
        SummaryConfig(
            provider=args.summary_provider,
            model=args.summary_model,
            base_url=args.summary_base_url,
            api_key_env=args.summary_api_key_env,
            timeout_seconds=args.summary_timeout_seconds,
            max_chars=args.summary_max_chars,
            language=args.summary_language,
        )
    )
    worker_task = asyncio.create_task(
        result_worker(websocket, recognizer, queue, corrector, session_transcript)
    )

    async def enqueue(audio: bytes, is_final: bool, start_seconds: float, end_seconds: float) -> None:
        nonlocal seq
        if not audio:
            return
        if not args.no_skip_silence_segments and rms_dbfs(audio, fmt.sample_width) <= args.skip_silence_dbfs:
            return
        seq += 1
        await queue.put(
            AudioJob(
                seq=seq,
                audio=audio,
                fmt=fmt,
                language=language,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                speaker=args.speaker_label or None,
                is_final=is_final,
                queued_at=time.perf_counter(),
            )
        )

    async def flush_buffer(is_final: bool) -> None:
        nonlocal buffer_start_seconds
        if not buffer:
            return
        audio = bytes(buffer)
        start_seconds = buffer_start_seconds
        end_seconds = start_seconds + len(audio) / fmt.bytes_per_second
        buffer.clear()
        buffer_start_seconds = end_seconds
        await enqueue(audio, is_final=is_final, start_seconds=start_seconds, end_seconds=end_seconds)

    async def emit_final_diarization() -> list[CaptionSegment]:
        nonlocal seq
        if args.no_final_diarization or not args.spk_model or not session_audio:
            return []

        audio = bytes(session_audio)
        seq += 1
        job = AudioJob(
            seq=seq,
            audio=audio,
            fmt=fmt,
            language=language,
            start_seconds=0.0,
            end_seconds=len(audio) / fmt.bytes_per_second,
            speaker=args.speaker_label or None,
            is_final=True,
            queued_at=time.perf_counter(),
        )
        started_at = time.perf_counter()
        recognition = await asyncio.to_thread(
            recognizer.transcribe_pcm, job.audio, job.fmt, job.language, True
        )
        segments = build_caption_segments(job, recognition, corrector)
        text = merge_segment_texts([segment.text for segment in segments])
        if not text:
            return []
        await send_json(
            websocket,
            build_result_payload(
                job=job,
                text=text,
                raw_text=recognition.raw_text,
                transcript=text,
                segments=segments,
                audio_seconds=len(audio) / fmt.bytes_per_second,
                latency_seconds=time.perf_counter() - started_at,
                queue_latency_seconds=started_at - job.queued_at,
                final_pass=True,
                replace=True,
            ),
        )
        session_transcript.transcript = text
        session_transcript.segments = list(segments)
        return segments

    async def emit_summary(segments: list[CaptionSegment]) -> None:
        if not summary_client.enabled or not segments:
            return
        try:
            started_at = time.perf_counter()
            summary = await asyncio.to_thread(summary_client.summarize, segments)
            if summary is None:
                return
            await send_json(
                websocket,
                {
                    "type": "summary",
                    "protocol": "meeting.v1",
                    "provider": args.summary_provider,
                    "model": args.summary_model,
                    "summary": summary,
                    "latency_seconds": round(time.perf_counter() - started_at, 3),
                },
            )
        except Exception as exc:
            traceback.print_exc()
            await send_json(websocket, {"type": "warning", "message": f"Meeting summary failed: {exc}"})

    async def finish_session() -> None:
        await flush_buffer(True)
        await queue.join()
        final_segments = await emit_final_diarization()
        await emit_summary(final_segments or session_transcript.segments)
        await send_json(websocket, {"type": "done"})

    await send_json(
        websocket,
        {
            "type": "ready",
            "protocol": "meeting.v1",
            "sample_rate": fmt.sample_rate,
            "channels": fmt.channels,
            "sample_width": fmt.sample_width,
            "segment_seconds": args.segment_seconds,
            "split_mode": args.split_mode,
            "realtime": args.split_mode != "session",
            "min_segment_seconds": args.min_segment_seconds,
            "max_segment_seconds": args.max_segment_seconds,
            "silence_ms": args.silence_ms,
            "silence_dbfs": args.silence_dbfs,
            "vad": {
                "type": "rms_silence" if args.split_mode == "silence" else args.split_mode,
                "silence_ms": args.silence_ms,
                "silence_dbfs": args.silence_dbfs,
                "min_segment_seconds": args.min_segment_seconds,
                "max_segment_seconds": args.max_segment_seconds,
            },
            "language": "auto" if language is None else language,
            "speaker": args.speaker_label or None,
            "speaker_diarization": bool(args.spk_model),
            "punctuation": bool(args.punc_model),
            "final_diarization": bool(args.spk_model and not args.no_final_diarization),
            "summary": {
                "enabled": summary_client.enabled,
                "provider": args.summary_provider,
                "model": args.summary_model if summary_client.enabled else None,
            },
        },
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            audio_message = message.get("bytes")
            if audio_message is not None:
                buffer.extend(audio_message)
                session_audio.extend(audio_message)
                if len(buffer) > max_buffer_bytes:
                    drop_bytes = len(buffer) - max_buffer_bytes
                    frame_size = fmt.channels * fmt.sample_width
                    drop_bytes -= drop_bytes % frame_size
                    if drop_bytes <= 0:
                        drop_bytes = min(frame_size, len(buffer))
                    del buffer[:drop_bytes]
                    buffer_start_seconds += drop_bytes / fmt.bytes_per_second
                    await send_json(
                        websocket,
                        {
                            "type": "warning",
                            "message": f"Dropped {drop_bytes} buffered bytes because recognition is lagging.",
                        },
                    )

                if args.split_mode == "session":
                    continue

                while True:
                    if args.split_mode == "fixed":
                        split_at = segment_bytes if len(buffer) >= segment_bytes else None
                    else:
                        split_at = find_silence_split(
                            buffer,
                            fmt,
                            min_segment_bytes,
                            max_segment_bytes,
                            silence_bytes,
                            args.silence_dbfs,
                        )
                    if split_at is None:
                        break
                    audio = bytes(buffer[:split_at])
                    start_seconds = buffer_start_seconds
                    end_seconds = start_seconds + len(audio) / fmt.bytes_per_second
                    del buffer[:split_at]
                    buffer_start_seconds = end_seconds
                    await enqueue(audio, is_final=False, start_seconds=start_seconds, end_seconds=end_seconds)
                continue

            text_message = message.get("text")
            if text_message is None:
                await send_json(websocket, {"type": "error", "message": "Expected binary PCM audio or JSON text."})
                continue

            should_stop, new_language = await handle_text_message(
                websocket, text_message, finish_session, fmt, language
            )
            if new_language is not _UNCHANGED:
                language = new_language
            if should_stop:
                break

    except WebSocketDisconnect:
        pass
    finally:
        await queue.put(None)
        await queue.join()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


_UNCHANGED = object()


async def handle_text_message(
    websocket: WebSocket,
    message: str,
    finish_session: Any,
    fmt: AudioFormat,
    language: str | None,
) -> tuple[bool, str | None | object]:
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        await send_json(websocket, {"type": "error", "message": "Text messages must be valid JSON."})
        return False, _UNCHANGED

    message_type = payload.get("type")
    if message_type == "config":
        try:
            new_fmt = parse_audio_format(payload, fmt)
            new_language = normalize_language(payload.get("language", language))
        except ValueError as exc:
            await send_json(websocket, {"type": "error", "message": str(exc)})
            return False, _UNCHANGED
        await send_json(
            websocket,
            {
                "type": "configured",
                "sample_rate": new_fmt.sample_rate,
                "channels": new_fmt.channels,
                "sample_width": new_fmt.sample_width,
                "language": "auto" if new_language is None else new_language,
            },
        )
        return False, new_language

    if message_type in {"stop", "eof", "end"}:
        await finish_session()
        return True, _UNCHANGED

    if message_type == "ping":
        await send_json(websocket, {"type": "pong"})
        return False, _UNCHANGED

    await send_json(websocket, {"type": "error", "message": f"Unknown message type: {message_type}"})
    return False, _UNCHANGED


async def result_worker(
    websocket: WebSocket,
    recognizer: FunASRRecognizer,
    queue: asyncio.Queue[AudioJob | None],
    corrector: TextCorrector,
    session_transcript: SessionTranscript,
) -> None:
    transcript = ""
    while True:
        job = await queue.get()
        try:
            if job is None:
                return

            started_at = time.perf_counter()
            recognition = await asyncio.to_thread(recognizer.transcribe_pcm, job.audio, job.fmt, job.language)
            segments = build_caption_segments(job, recognition, corrector)
            raw_text = recognition.raw_text
            text = merge_segment_texts([segment.text for segment in segments])
            transcript = merge_transcript(transcript, text)
            session_transcript.transcript = transcript
            session_transcript.segments.extend(segment for segment in segments if segment.text)
            duration_seconds = len(job.audio) / job.fmt.bytes_per_second
            latency_seconds = time.perf_counter() - started_at
            queue_latency_seconds = started_at - job.queued_at
            await send_json(
                websocket,
                build_result_payload(
                    job=job,
                    text=text,
                    raw_text=raw_text,
                    transcript=transcript,
                    segments=segments,
                    audio_seconds=duration_seconds,
                    latency_seconds=latency_seconds,
                    queue_latency_seconds=queue_latency_seconds,
                ),
            )
        except WebSocketDisconnect:
            return
        except Exception as exc:
            traceback.print_exc()
            try:
                await send_json(websocket, {"type": "error", "message": str(exc)})
            except (RuntimeError, WebSocketDisconnect):
                return
        finally:
            queue.task_done()


def build_caption_segments(
    job: AudioJob,
    recognition: RecognitionResult,
    corrector: TextCorrector,
) -> list[CaptionSegment]:
    segments: list[CaptionSegment] = []
    if recognition.segments:
        for index, segment in enumerate(recognition.segments, start=1):
            raw_text = segment.raw_text
            text = corrector.correct(raw_text)
            start_seconds = job.start_seconds + segment.start_seconds
            end_seconds = job.start_seconds + segment.end_seconds
            if end_seconds <= start_seconds:
                end_seconds = job.end_seconds
            segments.append(
                CaptionSegment(
                    id=job.seq if len(recognition.segments) == 1 else f"{job.seq}.{index}",
                    speaker=segment.speaker or job.speaker,
                    text=text,
                    raw_text=raw_text,
                    start_seconds=start_seconds,
                    end_seconds=min(end_seconds, job.end_seconds),
                )
            )

    if segments:
        return segments

    return [
        CaptionSegment(
            id=job.seq,
            speaker=job.speaker,
            text=corrector.correct(recognition.raw_text),
            raw_text=recognition.raw_text,
            start_seconds=job.start_seconds,
            end_seconds=job.end_seconds,
        )
    ]


def build_result_payload(
    job: AudioJob,
    text: str,
    raw_text: str,
    transcript: str,
    segments: list[CaptionSegment] | None,
    audio_seconds: float,
    latency_seconds: float,
    queue_latency_seconds: float,
    final_pass: bool = False,
    replace: bool = False,
) -> dict[str, Any]:
    start = round(job.start_seconds, 3)
    end = round(job.end_seconds, 3)
    segment_payloads = [caption_segment_to_payload(segment) for segment in segments or []]
    if not segment_payloads:
        segment_payloads = [
            {
                "id": job.seq,
                "speaker": job.speaker,
                "text": text,
                "raw_text": raw_text,
                "start": start,
                "end": end,
                "partial": False,
                "stable": True,
            }
        ]
    primary_segment = segment_payloads[0]
    return {
        "type": "result",
        "protocol": "meeting.v1",
        "seq": job.seq,
        "speaker": primary_segment["speaker"],
        "text": text,
        "raw_text": raw_text,
        "transcript": transcript,
        "start": start,
        "end": end,
        "partial": False,
        "stable": True,
        "segment": primary_segment,
        "segments": segment_payloads,
        "is_final": job.is_final,
        "final_pass": final_pass,
        "replace": replace,
        "audio_seconds": round(audio_seconds, 3),
        "latency_seconds": round(latency_seconds, 3),
        "queue_latency_seconds": round(queue_latency_seconds, 3),
    }


def caption_segment_to_payload(segment: CaptionSegment) -> dict[str, Any]:
    return {
        "id": segment.id,
        "speaker": segment.speaker,
        "text": segment.text,
        "raw_text": segment.raw_text,
        "start": round(segment.start_seconds, 3),
        "end": round(segment.end_seconds, 3),
        "partial": False,
        "stable": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FunASR realtime WebSocket server.")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8567, help="WebSocket port.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Local FunASR model directory.")
    parser.add_argument("--device", default="auto", help='Device, for example "cuda:0", "cpu", or "auto".')
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Recognition language: auto, zh, or en.",
    )
    parser.add_argument("--hotwords", default="", help="Comma-separated hotwords passed to FunASR.")
    parser.add_argument(
        "--correction",
        action="append",
        default=[],
        help="Text correction rule in wrong=right format. Can be used multiple times.",
    )
    parser.add_argument("--corrections-file", type=Path, default=None, help="Text correction JSON or txt file.")
    parser.add_argument("--no-filter-fillers", action="store_true", help="Disable spoken filler word filtering.")
    parser.add_argument(
        "--filler-word",
        action="append",
        default=[],
        help="Extra spoken filler word to remove. Can be used multiple times.",
    )
    parser.add_argument("--filler-words-file", type=Path, default=None, help="Text file with one filler word per line.")
    parser.add_argument("--batch-size", type=int, default=1, help="FunASR batch size.")
    parser.add_argument("--speaker-label", default="S1", help="Speaker label assigned before diarization is enabled.")
    parser.add_argument(
        "--split-mode",
        choices=["silence", "fixed", "session"],
        default="silence",
        help="Audio split mode. silence is the meeting realtime default; session recognizes after stop.",
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=3.0,
        help="Audio seconds per recognition job in fixed split mode.",
    )
    parser.add_argument("--min-segment-seconds", type=float, default=1.2, help="Minimum segment length in silence mode.")
    parser.add_argument("--max-segment-seconds", type=float, default=6.0, help="Maximum segment length in silence mode.")
    parser.add_argument("--silence-ms", type=int, default=500, help="Silence duration needed to split audio.")
    parser.add_argument("--silence-dbfs", type=float, default=-38.0, help="Frame RMS dBFS threshold for silence.")
    parser.add_argument(
        "--skip-silence-dbfs",
        type=float,
        default=-55.0,
        help="Do not send segments quieter than this dBFS level to FunASR.",
    )
    parser.add_argument(
        "--no-skip-silence-segments",
        action="store_true",
        help="Disable skipping of near-silent segments before ASR.",
    )
    parser.add_argument("--max-buffer-seconds", type=float, default=30.0, help="Maximum queued audio buffer per client.")
    parser.add_argument("--queue-size", type=int, default=8, help="Maximum pending recognition jobs per client.")
    parser.add_argument("--max-message-mb", type=int, default=20, help="Maximum WebSocket message size.")
    parser.add_argument("--vad-model", default=None, help="Optional FunASR VAD model name, e.g. fsmn-vad.")
    parser.add_argument(
        "--vad-max-segment-ms",
        type=int,
        default=6000,
        help="Maximum VAD segment length passed to FunASR for final diarization.",
    )
    parser.add_argument("--punc-model", default=None, help='Optional FunASR punctuation model, e.g. "ct-punc".')
    parser.add_argument("--spk-model", default=None, help='Optional FunASR speaker model, e.g. "cam++".')
    parser.add_argument(
        "--preset-speakers",
        type=int,
        default=None,
        help="Optional expected speaker count for CAM++ clustering.",
    )
    parser.add_argument(
        "--no-final-diarization",
        action="store_true",
        help="Disable the full-session speaker diarization pass after stop.",
    )
    parser.add_argument(
        "--summary-provider",
        choices=["none", "local", "openai-compatible"],
        default="none",
        help="Optional meeting summary provider. none disables summaries; openai-compatible uses /chat/completions.",
    )
    parser.add_argument("--summary-model", default="gpt-4.1-mini", help="LLM model used for meeting summaries.")
    parser.add_argument(
        "--summary-base-url",
        default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL for meeting summaries.",
    )
    parser.add_argument(
        "--summary-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the summary API key.",
    )
    parser.add_argument(
        "--summary-timeout-seconds",
        type=float,
        default=60.0,
        help="Timeout for one meeting summary request.",
    )
    parser.add_argument(
        "--summary-max-chars",
        type=int,
        default=30000,
        help="Maximum transcript characters sent to the summary model.",
    )
    parser.add_argument("--summary-language", default="zh-CN", help="Language used for generated meeting summaries.")
    parser.add_argument("--remote-code", type=Path, default=None, help="Optional local model.py path.")
    parser.add_argument("--no-itn", action="store_true", help="Disable inverse text normalization.")
    return parser.parse_args()


async def run_server(args: argparse.Namespace) -> None:
    config = uvicorn.Config(
        create_app(args),
        host=args.host,
        port=args.port,
        log_level="info",
        ws_max_size=args.max_message_mb * 1024 * 1024,
    )
    server = uvicorn.Server(config)
    await server.serve()


def create_app(args: argparse.Namespace) -> FastAPI:
    hotwords = [item.strip() for item in args.hotwords.split(",") if item.strip()]
    recognizer = FunASRRecognizer(
        model_dir=args.model_dir,
        device=args.device,
        language=normalize_language(args.language),
        itn=not args.no_itn,
        hotwords=hotwords,
        batch_size=args.batch_size,
        vad_model=args.vad_model,
        vad_max_segment_ms=args.vad_max_segment_ms,
        punc_model=args.punc_model,
        spk_model=args.spk_model,
        preset_speakers=args.preset_speakers,
        remote_code=args.remote_code,
    )

    app = FastAPI(title="FunASR Realtime WebSocket Server")
    app.state.recognizer = recognizer
    app.state.args = args

    @app.on_event("startup")
    async def startup() -> None:
        await asyncio.to_thread(recognizer.load)
        print(f"Serving WebSocket ASR on ws://{args.host}:{args.port}/ws")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "ok": recognizer.model is not None,
                "model_dir": str(args.model_dir),
                "vad_model": args.vad_model,
                "vad_max_segment_ms": args.vad_max_segment_ms,
                "punc_model": args.punc_model,
                "spk_model": args.spk_model,
                "preset_speakers": args.preset_speakers,
                "summary_provider": args.summary_provider,
                "summary_model": args.summary_model if args.summary_provider != "none" else None,
                "port": args.port,
                "websocket": "/ws",
            }
        )

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await handle_client(websocket, recognizer, args)

    return app


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        print("Server stopped.")


if __name__ == "__main__":
    main()
