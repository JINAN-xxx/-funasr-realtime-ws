from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


FILLER_WORDS = [
    "嗯",
    "啊",
    "呃",
    "额",
    "这个",
    "那个",
    "就是",
    "然后呢",
    "对吧",
    "是吧",
    "你知道吧",
    "就是说",
    "怎么说呢",
]


class TextCorrector:
    def __init__(
        self,
        replacements: dict[str, str] | None = None,
        filler_words: list[str] | None = None,
        filter_fillers: bool = True,
    ) -> None:
        self.replacements = replacements or {}
        self.filler_words = sorted(filler_words or [], key=len, reverse=True)
        self.filter_fillers = filter_fillers

    @classmethod
    def from_sources(
        cls,
        inline_rules: list[str] | None,
        rules_file: Path | None,
        inline_filler_words: list[str] | None = None,
        filler_words_file: Path | None = None,
        filter_fillers: bool = True,
    ) -> "TextCorrector":
        replacements: dict[str, str] = {}
        if rules_file is not None:
            replacements.update(load_replacements_file(rules_file))
        for rule in inline_rules or []:
            wrong, right = parse_replacement_rule(rule)
            replacements[wrong] = right

        filler_words = list(FILLER_WORDS)
        if filler_words_file is not None:
            filler_words.extend(load_word_list_file(filler_words_file))
        filler_words.extend(word.strip() for word in inline_filler_words or [] if word.strip())
        return cls(replacements, dedupe_keep_order(filler_words), filter_fillers)

    def correct(self, text: str) -> str:
        corrected = normalize_text(text)
        for wrong, right in self.replacements.items():
            if wrong:
                corrected = corrected.replace(wrong, right)
        if self.filter_fillers:
            corrected = filter_filler_words(corrected, self.filler_words)
        corrected = cleanup_after_filter(corrected)
        return corrected


def normalize_text(text: str) -> str:
    text = text.strip()
    while "  " in text:
        text = text.replace("  ", " ")
    return text


def load_replacements_file(path: Path) -> dict[str, str]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Correction file not found: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON correction file must be an object: {\"wrong\": \"right\"}.")
        return {str(key): str(value) for key, value in data.items()}

    replacements: dict[str, str] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            wrong, right = parse_replacement_rule(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        replacements[wrong] = right
    return replacements


def load_word_list_file(path: Path) -> list[str]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Filler word file not found: {path}")

    words: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.append(line)
    return words


def parse_replacement_rule(rule: str) -> tuple[str, str]:
    if "=" not in rule:
        raise ValueError("Correction rule must use wrong=right format.")
    wrong, right = rule.split("=", 1)
    wrong = wrong.strip()
    right = right.strip()
    if not wrong:
        raise ValueError("Correction rule has an empty wrong side.")
    return wrong, right


def filter_filler_words(text: str, filler_words: list[str]) -> str:
    filtered = text
    for word in filler_words:
        if not word:
            continue
        filtered = filtered.replace(word, "")
    return filtered


def cleanup_after_filter(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"\s+([,.!?;:，。！？；：、])", r"\1", text)
    text = re.sub(r"([，。！？；：、]){2,}", r"\1", text)
    text = text.strip(" ，。！？；：、")
    return text.strip()


def dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def merge_transcript(previous: str, current: str) -> str:
    previous = previous.strip()
    current = current.strip()
    if not previous:
        return current
    if not current:
        return previous

    current = trim_overlap(previous, current)
    if not current:
        return previous
    if needs_space(previous[-1], current[0]):
        return f"{previous} {current}"
    return f"{previous}{current}"


def trim_overlap(previous: str, current: str) -> str:
    max_len = min(len(previous), len(current), 24)
    for size in range(max_len, 0, -1):
        if previous[-size:] == current[:size]:
            return current[size:].lstrip()
    return current


def needs_space(left: str, right: str) -> bool:
    if left in "([{/<\"'":
        return False
    if right in ".,!?;:)]}/，。！？；：、\"'":
        return False
    return is_ascii_word_char(left) and is_ascii_word_char(right)


def is_ascii_word_char(value: str) -> bool:
    return value.isascii() and (value.isalnum() or value in "_%")
