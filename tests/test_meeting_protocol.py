from __future__ import annotations

from ars.server import (
    AudioFormat,
    AudioJob,
    CaptionSegment,
    RecognitionResult,
    build_caption_segments,
    build_recognition_result,
    build_result_payload,
)
from ars.text_corrector import TextCorrector


def test_build_result_payload_exposes_meeting_segment_fields() -> None:
    job = AudioJob(
        seq=3,
        audio=b"\x00\x00" * 1600,
        fmt=AudioFormat(),
        language="中文",
        start_seconds=1.23456,
        end_seconds=1.33456,
        speaker="S1",
        is_final=False,
        queued_at=10.0,
    )

    payload = build_result_payload(
        job=job,
        text="我们讨论预算",
        raw_text="我们讨论预算",
        transcript="我们讨论预算",
        segments=None,
        audio_seconds=0.1,
        latency_seconds=0.23456,
        queue_latency_seconds=0.01234,
    )

    assert payload["protocol"] == "meeting.v1"
    assert payload["speaker"] == "S1"
    assert payload["start"] == 1.235
    assert payload["end"] == 1.335
    assert payload["partial"] is False
    assert payload["stable"] is True
    assert payload["latency_seconds"] == 0.235
    assert payload["queue_latency_seconds"] == 0.012
    assert payload["segment"] == {
        "id": 3,
        "speaker": "S1",
        "text": "我们讨论预算",
        "raw_text": "我们讨论预算",
        "start": 1.235,
        "end": 1.335,
        "partial": False,
        "stable": True,
    }
    assert payload["segments"] == [payload["segment"]]


def test_build_result_payload_exposes_multiple_speaker_segments() -> None:
    job = AudioJob(
        seq=4,
        audio=b"\x00\x00" * 32000,
        fmt=AudioFormat(),
        language="中文",
        start_seconds=10.0,
        end_seconds=12.0,
        speaker="S1",
        is_final=True,
        queued_at=10.0,
    )
    segments = [
        CaptionSegment(
            id="4.1",
            speaker="S1",
            text="先说预算",
            raw_text="先说预算",
            start_seconds=10.0,
            end_seconds=10.8,
        ),
        CaptionSegment(
            id="4.2",
            speaker="S2",
            text="我补充风险",
            raw_text="我补充风险",
            start_seconds=10.9,
            end_seconds=12.0,
        ),
    ]

    payload = build_result_payload(
        job=job,
        text="先说预算我补充风险",
        raw_text="先说预算我补充风险",
        transcript="先说预算我补充风险",
        segments=segments,
        audio_seconds=2.0,
        latency_seconds=0.3,
        queue_latency_seconds=0.02,
    )

    assert payload["speaker"] == "S1"
    assert payload["segment"]["speaker"] == "S1"
    assert payload["segments"] == [
        {
            "id": "4.1",
            "speaker": "S1",
            "text": "先说预算",
            "raw_text": "先说预算",
            "start": 10.0,
            "end": 10.8,
            "partial": False,
            "stable": True,
        },
        {
            "id": "4.2",
            "speaker": "S2",
            "text": "我补充风险",
            "raw_text": "我补充风险",
            "start": 10.9,
            "end": 12.0,
            "partial": False,
            "stable": True,
        },
    ]


def test_sentence_info_maps_to_caption_segments() -> None:
    result = build_recognition_result(
        [
            {
                "text": "先说预算我补充风险",
                "sentence_info": [
                    {"spk": 0, "start": 0, "end": 800, "text": "先说预算"},
                    {"spk": 1, "start": 900, "end": 2000, "text": "我补充风险"},
                ],
            }
        ]
    )
    job = AudioJob(
        seq=5,
        audio=b"\x00\x00" * 32000,
        fmt=AudioFormat(),
        language="中文",
        start_seconds=20.0,
        end_seconds=22.0,
        speaker="S1",
        is_final=False,
        queued_at=10.0,
    )

    segments = build_caption_segments(job, result, TextCorrector(filter_fillers=False))

    assert result == RecognitionResult(
        raw_text="先说预算我补充风险",
        segments=result.segments,
    )
    assert [(segment.speaker, segment.text, segment.start_seconds, segment.end_seconds) for segment in segments] == [
        ("S1", "先说预算", 20.0, 20.8),
        ("S2", "我补充风险", 20.9, 22.0),
    ]
