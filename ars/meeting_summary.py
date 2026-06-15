from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse


SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "owner": {"type": "string"},
                    "task": {"type": "string"},
                    "due": {"type": "string"},
                },
                "required": ["owner", "task", "due"],
            },
        },
        "risks": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "decisions", "action_items", "risks", "open_questions", "keywords"],
}


@dataclass(frozen=True)
class SummaryConfig:
    provider: str = "none"
    model: str = "gpt-4.1-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 60.0
    max_chars: int = 30000
    language: str = "zh-CN"


class MeetingSummaryClient:
    def __init__(self, config: SummaryConfig) -> None:
        self.config = config

    @property
    def enabled(self) -> bool:
        return self.config.provider != "none"

    def summarize(self, segments: Sequence[Any]) -> dict[str, Any] | None:
        transcript = format_transcript(segments, max_chars=self.config.max_chars)
        if not transcript:
            return None
        if self.config.provider == "local":
            return build_local_summary(transcript)
        if self.config.provider == "openai-compatible":
            return summarize_openai_compatible(self.config, transcript)
        raise ValueError(f"Unsupported summary provider: {self.config.provider}")


def format_transcript(segments: Sequence[Any], max_chars: int) -> str:
    lines: list[str] = []
    for segment in segments:
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            continue
        speaker = str(getattr(segment, "speaker", "") or "S1").strip() or "S1"
        start_seconds = float(getattr(segment, "start_seconds", 0.0) or 0.0)
        end_seconds = float(getattr(segment, "end_seconds", start_seconds) or start_seconds)
        lines.append(f"[{format_time(start_seconds)}-{format_time(end_seconds)}] {speaker}: {text}")

    transcript = "\n".join(lines).strip()
    if max_chars > 0 and len(transcript) > max_chars:
        return transcript[:max_chars].rstrip() + "\n[内容过长，后续转写已截断]"
    return transcript


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:04.1f}"


def build_local_summary(transcript: str) -> dict[str, Any]:
    compact = re.sub(r"\s+", " ", transcript).strip()
    summary = compact[:280].strip()
    if len(compact) > len(summary):
        summary += "..."
    return normalize_summary(
        {
            "summary": summary,
            "decisions": [],
            "action_items": [],
            "risks": [],
            "open_questions": [],
            "keywords": extract_keywords(compact),
        }
    )


def extract_keywords(text: str) -> list[str]:
    words = re.findall(r"[\u4e00-\u9fff]{2,8}|[A-Za-z][A-Za-z0-9_-]{2,24}", text)
    stop_words = {"我们", "这个", "那个", "然后", "就是", "可以", "还是", "会议", "今天", "大家"}
    counts: dict[str, int] = {}
    for word in words:
        if word in stop_words or word.startswith("S"):
            continue
        counts[word] = counts.get(word, 0) + 1
    return [word for word, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:8]]


def summarize_openai_compatible(config: SummaryConfig, transcript: str) -> dict[str, Any]:
    import requests

    api_key = os.environ.get(config.api_key_env, "").strip()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif not is_local_base_url(config.base_url):
        raise RuntimeError(f"Missing API key. Set {config.api_key_env} or use a local compatible base URL.")

    endpoint = config.base_url.rstrip("/") + "/chat/completions"
    messages = build_messages(config.language, transcript)
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "meeting_minutes",
                "strict": True,
                "schema": SUMMARY_SCHEMA,
            },
        },
    }

    response = requests.post(endpoint, headers=headers, json=payload, timeout=config.timeout_seconds)
    if response.status_code >= 400 and "json_schema" in response.text:
        fallback_payload = dict(payload)
        fallback_payload["response_format"] = {"type": "json_object"}
        response = requests.post(endpoint, headers=headers, json=fallback_payload, timeout=config.timeout_seconds)
    response.raise_for_status()

    data = response.json()
    content = extract_chat_content(data)
    return normalize_summary(parse_json_object(content))


def build_messages(language: str, transcript: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是会议纪要助手。请只输出一个 JSON 对象，不要 Markdown，不要编造。"
                "如果转写里没有明确提到某类信息，对应数组留空。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"请用 {language} 生成会议纪要 JSON，字段为 summary、decisions、action_items、"
                "risks、open_questions、keywords。action_items 每项包含 owner、task、due，"
                "不知道就填空字符串。\n\n转写内容：\n"
                f"{transcript}"
            ),
        },
    ]


def extract_chat_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("LLM response did not include choices.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise RuntimeError("LLM response did not include a message.")
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise RuntimeError("LLM summary JSON must be an object.")
    return value


def normalize_summary(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": str(value.get("summary", "") or "").strip(),
        "decisions": normalize_string_list(value.get("decisions")),
        "action_items": normalize_action_items(value.get("action_items") or value.get("todos")),
        "risks": normalize_string_list(value.get("risks")),
        "open_questions": normalize_string_list(value.get("open_questions") or value.get("questions")),
        "keywords": normalize_string_list(value.get("keywords")),
    }


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, Iterable):
        return []
    items: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            items.append(text)
    return items


def normalize_action_items(value: Any) -> list[dict[str, str]]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Iterable):
        return []

    items: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            task = str(item.get("task") or item.get("content") or item.get("todo") or "").strip()
            owner = str(item.get("owner") or item.get("assignee") or "").strip()
            due = str(item.get("due") or item.get("deadline") or "").strip()
        else:
            task = str(item or "").strip()
            owner = ""
            due = ""
        if task:
            items.append({"owner": owner, "task": task, "due": due})
    return items


def is_local_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}
