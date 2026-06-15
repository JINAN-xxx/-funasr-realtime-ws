# Meeting Realtime Transcription Design

This branch turns the local FunASR WebSocket demo into a single-audio-stream meeting transcription MVP.

## Goals

- Browser microphone input, PCM 16 kHz mono.
- Low-latency segmented ASR output for meeting captions.
- Stable caption records with time ranges.
- A protocol that can later carry diarization and meeting summaries.

## Current MVP Pipeline

```text
Browser microphone
  -> PCM chunks over WebSocket
  -> RMS silence splitter as VAD-lite
  -> FunASR segment recognition
  -> text correction / filler filtering
  -> meeting.v1 caption payload
  -> browser caption timeline
```

The current implementation is segment-streaming, not token-streaming. It emits stable caption segments after VAD or fixed-window splits. This is the right first product step because meeting UX depends more on stable audio buffering, backpressure, and recoverable segments than on speculative token updates.

## WebSocket Protocol

Server ready message:

```json
{
  "type": "ready",
  "protocol": "meeting.v1",
  "sample_rate": 16000,
  "channels": 1,
  "sample_width": 2,
  "split_mode": "silence",
  "realtime": true,
  "vad": {
    "type": "rms_silence",
    "silence_ms": 500,
    "silence_dbfs": -38.0,
    "min_segment_seconds": 1.2,
    "max_segment_seconds": 6.0
  },
  "speaker": "S1"
}
```

Stable caption result:

```json
{
  "type": "result",
  "protocol": "meeting.v1",
  "seq": 1,
  "speaker": "S1",
  "text": "我们今天讨论Q3预算。",
  "raw_text": "我们今天讨论Q3预算",
  "transcript": "我们今天讨论Q3预算。",
  "start": 1.2,
  "end": 3.5,
  "partial": false,
  "stable": true,
  "segment": {
    "id": 1,
    "speaker": "S1",
    "text": "我们今天讨论Q3预算。",
    "raw_text": "我们今天讨论Q3预算",
    "start": 1.2,
    "end": 3.5,
    "partial": false,
    "stable": true
  },
  "latency_seconds": 0.42,
  "queue_latency_seconds": 0.01
}
```

The top-level fields keep compatibility with the previous UI and tests. New consumers should read `protocol`, `segment`, `start`, `end`, `speaker`, `partial`, and `stable`.

## Product Modules

### Audio Input

The browser captures microphone audio, down-samples to 16 kHz, converts to signed 16-bit PCM, and sends 100 ms binary chunks.

### VAD

The MVP uses server-side RMS silence splitting:

- `--split-mode silence`
- `--min-segment-seconds 1.2`
- `--max-segment-seconds 6.0`
- `--silence-ms 500`
- `--silence-dbfs -38`

Later options:

- WebRTC VAD before enqueueing.
- FunASR FSMN-VAD for more accurate speech ranges.
- Client-side VAD to reduce network traffic.

### ASR

FunASR is loaded once at server startup. Segment jobs are serialized through a per-recognizer lock so concurrent clients do not call the model at the same time.

### Postprocess

`TextCorrector` currently handles:

- whitespace normalization
- replacement rules
- filler-word filtering
- transcript overlap trimming

Future punctuation restoration should be a separate postprocess stage so ASR output, corrected captions, and final transcript remain inspectable.

### Speaker

The MVP assigns a fixed label, default `S1`, through `--speaker-label`.

Future diarization should produce speaker turns with timestamps and then merge ASR text by time overlap.

### Meeting Summary

Meeting summary is an offline module. It should run after the transcript has stable segments and should emit:

```json
{
  "summary": "",
  "decisions": [],
  "todos": []
}
```

Do not put summary generation in the realtime ASR path.

## Performance Targets

- Caption visible within 1 second after a speech segment ends.
- ASR segment inference below 300 ms on the target GPU where possible.
- Queue latency close to 0 under normal meeting load.
- Backpressure warnings if buffered audio is dropped.

## MVP Milestones

1. Realtime segmented ASR with stable captions.
2. Better VAD with visible speech state and fewer false splits.
3. Punctuation and sentence boundary postprocess.
4. Optional speaker diarization.
5. Offline LLM meeting summary.

