"""LLM-backed English→Spanish subtitle translation with glossary + chunks."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.subtitles.chunk import chunk_cues
from jarvis_media_processor.subtitles.srt import (
    SrtCue,
    apply_translations,
    parse_srt_file,
    write_srt_file,
)

logger = logging.getLogger(__name__)

_GLOSSARY_SYSTEM = """\
You extract a translation glossary for English→Spanish (Castilian) subtitles.
Return ONLY valid JSON of the form:
{"glossary": {"EnglishTerm": "SpanishTerm", ...}}
Include proper nouns (keep names that should stay unchanged mapped to themselves),
recurring slang, titles, and series-specific terms. Prefer consistent Castilian Spanish.
Do not invent entries for ordinary words.
"""

_TRANSLATE_SYSTEM = """\
You translate English subtitles into Spanish (Castilian Spain) for TV/film softsubs.
Rules:
- Preserve meaning, tone, and register; do not translate word-for-word when unnatural.
- Keep proper nouns / glossary entries as specified.
- Preserve inline markup tags such as <i>...</i>, <b>...</b>, {\an8}, etc.
- Keep line breaks inside a cue when they serve timing/readability.
- Do not invent dialogue; translate only the provided cue texts.
- Return ONLY valid JSON:
{"translations": [{"index": <int>, "text": "<spanish>"}, ...]}
Every input cue index must appear exactly once.
"""


class SubtitleTranslateError(RuntimeError):
    """Translation or glossary step failed."""


class TranslatorClient(Protocol):
    """Minimal LLM client for glossary + cue translation."""

    def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
        """Build a term glossary from cue texts."""

    def translate_chunk(
        self,
        cues: list[SrtCue],
        *,
        glossary: dict[str, str],
        prior_translations: list[tuple[str, str]],
    ) -> dict[int, str]:
        """Translate one chunk; return ``{cue_index: spanish_text}``."""


@dataclass(frozen=True)
class TranslateResult:
    """Paths produced by a subtitle translation run."""

    source_srt: Path
    output_srt: Path
    glossary: dict[str, str]
    cue_count: int
    chunk_count: int


def resolve_openai_api_key(settings: Settings | None = None) -> str:
    """Resolve API key from settings or ``OPENAI_API_KEY`` / ``JMP_OPENAI_API_KEY``."""
    cfg = settings or get_settings()
    key = (cfg.openai_api_key or "").strip()
    if key:
        return key
    for env_name in ("OPENAI_API_KEY", "JMP_OPENAI_API_KEY"):
        value = (os.environ.get(env_name) or "").strip()
        if value:
            return value
    raise SubtitleTranslateError(
        "OpenAI API key not set. Export OPENAI_API_KEY or JMP_OPENAI_API_KEY "
        "(see .env.example)."
    )


class OpenAITranslator:
    """OpenAI Chat Completions translator (JSON object responses)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.2,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._temperature = temperature

    def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
        sample = cues
        # Cap prompt size for very long episodes.
        if len(sample) > 400:
            step = max(1, len(sample) // 400)
            sample = sample[::step][:400]
        payload = [{"index": c.index, "text": c.text} for c in sample]
        raw = self._chat_json(
            _GLOSSARY_SYSTEM,
            "Extract glossary terms from these subtitle cues:\n"
            + json.dumps(payload, ensure_ascii=False),
        )
        glossary = raw.get("glossary", raw)
        if not isinstance(glossary, dict):
            raise SubtitleTranslateError("Glossary response was not a JSON object")
        out: dict[str, str] = {}
        for key, value in glossary.items():
            if isinstance(key, str) and isinstance(value, str) and key.strip():
                out[key.strip()] = value.strip()
        return out

    def translate_chunk(
        self,
        cues: list[SrtCue],
        *,
        glossary: dict[str, str],
        prior_translations: list[tuple[str, str]],
    ) -> dict[int, str]:
        body: dict[str, object] = {
            "glossary": _glossary_relevant_to_cues(glossary, cues),
            "cues": [{"index": c.index, "text": c.text} for c in cues],
        }
        if prior_translations:
            body["prior_context"] = [
                {"english": eng, "spanish": spa} for eng, spa in prior_translations
            ]
        raw = self._chat_json(
            _TRANSLATE_SYSTEM,
            "Translate these subtitle cues:\n" + json.dumps(body, ensure_ascii=False),
        )
        items = raw.get("translations")
        if not isinstance(items, list):
            raise SubtitleTranslateError("Translation response missing 'translations' list")
        result: dict[int, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            text = item.get("text")
            if isinstance(index, int) and isinstance(text, str):
                result[index] = text
            elif isinstance(index, str) and index.isdigit() and isinstance(text, str):
                result[int(index)] = text
        missing = [c.index for c in cues if c.index not in result]
        if missing:
            raise SubtitleTranslateError(
                f"Translation missing cue indexes: {missing[:10]}"
                + ("…" if len(missing) > 10 else "")
            )
        return {c.index: result[c.index] for c in cues}

    def _chat_json(self, system: str, user: str) -> dict[str, object]:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = response.choices[0].message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise SubtitleTranslateError(
                f"Model returned invalid JSON: {content[:200]!r}"
            ) from exc
        if not isinstance(data, dict):
            raise SubtitleTranslateError("Model JSON root must be an object")
        return cast(dict[str, Any], data)


def _glossary_relevant_to_cues(
    glossary: dict[str, str], cues: list[SrtCue]
) -> dict[str, str]:
    """Keep only glossary entries whose English key appears in this chunk.

    Cuts prompt tokens on long series glossaries without dropping terms that
    the model needs for the current cues.
    """
    if not glossary:
        return {}
    blob = "\n".join(c.text for c in cues).lower()
    return {key: value for key, value in glossary.items() if key.lower() in blob}


def load_glossary_file(path: Path | str | None) -> dict[str, str]:
    """Load a JSON glossary ``{english: spanish}``; empty if path is None."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise SubtitleTranslateError(f"Glossary file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SubtitleTranslateError(f"Glossary file must be a JSON object: {p}")
    out: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(key, str) and isinstance(value, str):
            out[key] = value
    return out


def write_glossary_file(path: Path | str, glossary: dict[str, str]) -> Path:
    """Write glossary JSON (UTF-8, sorted keys)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(sorted(glossary.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def merge_glossaries(*parts: dict[str, str]) -> dict[str, str]:
    """Merge glossaries; later maps override earlier keys."""
    merged: dict[str, str] = {}
    for part in parts:
        merged.update(part)
    return merged


def translate_srt_cues(
    cues: list[SrtCue],
    client: TranslatorClient,
    *,
    min_cues: int,
    max_cues: int,
    glossary: dict[str, str] | None = None,
    build_glossary: bool = True,
    context_cues: int = 4,
) -> tuple[list[SrtCue], dict[str, str]]:
    """Translate cues with optional glossary pass and contextual chunks."""
    gloss = dict(glossary or {})
    if build_glossary:
        extracted = client.extract_glossary(cues)
        gloss = merge_glossaries(extracted, gloss)

    chunks = chunk_cues(cues, min_cues=min_cues, max_cues=max_cues)
    translations: dict[int, str] = {}
    prior: list[tuple[str, str]] = []
    for chunk in chunks:
        chunk_map = _translate_chunk_with_retries(
            client,
            chunk,
            glossary=gloss,
            prior_translations=prior,
        )
        translations.update(chunk_map)
        # Rolling context: last N english/spanish pairs from this chunk.
        pairs = [(c.text, chunk_map[c.index]) for c in chunk]
        prior = pairs[-max(0, context_cues) :] if context_cues > 0 else []

    return apply_translations(cues, translations), gloss


def _translate_chunk_with_retries(
    client: TranslatorClient,
    chunk: list[SrtCue],
    *,
    glossary: dict[str, str],
    prior_translations: list[tuple[str, str]],
    max_attempts: int = 3,
) -> dict[int, str]:
    """Translate a chunk; retry missing indexes; split on truncated JSON."""
    if not chunk:
        return {}
    remaining = list(chunk)
    merged: dict[int, str] = {}
    prior = list(prior_translations)
    last_missing: list[int] = []
    for attempt in range(1, max_attempts + 1):
        try:
            chunk_map = client.translate_chunk(
                remaining,
                glossary=glossary,
                prior_translations=prior,
            )
        except SubtitleTranslateError as exc:
            # Oversized chunks often truncate JSON; split and translate halves.
            if len(remaining) >= 2 and "invalid json" in str(exc).lower():
                mid = len(remaining) // 2
                logger.warning(
                    "Invalid JSON for %d cues; splitting into %d + %d",
                    len(remaining),
                    mid,
                    len(remaining) - mid,
                )
                left = _translate_chunk_with_retries(
                    client,
                    remaining[:mid],
                    glossary=glossary,
                    prior_translations=prior,
                    max_attempts=max_attempts,
                )
                right = _translate_chunk_with_retries(
                    client,
                    remaining[mid:],
                    glossary=glossary,
                    prior_translations=prior,
                    max_attempts=max_attempts,
                )
                merged.update(left)
                merged.update(right)
                last_missing = [c.index for c in chunk if c.index not in merged]
                if not last_missing:
                    return {c.index: merged[c.index] for c in chunk}
                remaining = [c for c in chunk if c.index in set(last_missing)]
                continue
            raise
        merged.update(chunk_map)
        last_missing = [c.index for c in chunk if c.index not in merged]
        if not last_missing:
            return {c.index: merged[c.index] for c in chunk}
        remaining = [c for c in chunk if c.index in set(last_missing)]
        logger.warning(
            "Translation attempt %d/%d missing cue indexes %s; retrying",
            attempt,
            max_attempts,
            last_missing[:10],
        )
    raise SubtitleTranslateError(
        f"Translation missing cue indexes after {max_attempts} attempts: "
        f"{last_missing[:10]}"
        + ("…" if len(last_missing) > 10 else "")
    )


def translate_srt_file(
    source_srt: Path | str,
    output_srt: Path | str,
    *,
    settings: Settings | None = None,
    client: TranslatorClient | None = None,
    glossary_path: Path | str | None = None,
    glossary: dict[str, str] | None = None,
    glossary_out: Path | str | None = None,
    build_glossary: bool | None = None,
) -> TranslateResult:
    """Translate an SRT file to Spanish and write ``output_srt``."""
    cfg = settings or get_settings()
    source = Path(source_srt)
    output = Path(output_srt)
    cues = parse_srt_file(source)
    if not cues:
        raise SubtitleTranslateError(f"Source SRT has no cues: {source}")

    translator = client
    if translator is None:
        api_key = resolve_openai_api_key(cfg)
        translator = OpenAITranslator(
            api_key=api_key,
            model=cfg.subtitle_translate_model,
            temperature=cfg.subtitle_translate_temperature,
        )

    seed_glossary = merge_glossaries(load_glossary_file(glossary_path), glossary or {})
    do_glossary = (
        cfg.subtitle_glossary_enabled if build_glossary is None else build_glossary
    )
    translated, gloss = translate_srt_cues(
        cues,
        translator,
        min_cues=cfg.subtitle_chunk_min_cues,
        max_cues=cfg.subtitle_chunk_max_cues,
        glossary=seed_glossary,
        build_glossary=do_glossary,
        context_cues=cfg.subtitle_chunk_context_cues,
    )
    write_srt_file(output, translated)
    if glossary_out is not None:
        write_glossary_file(glossary_out, gloss)

    chunk_count = len(
        chunk_cues(
            cues,
            min_cues=cfg.subtitle_chunk_min_cues,
            max_cues=cfg.subtitle_chunk_max_cues,
        )
    )
    logger.info(
        "Translated %d cues in %d chunk(s) → %s",
        len(cues),
        chunk_count,
        output,
    )
    return TranslateResult(
        source_srt=source.resolve(),
        output_srt=output.resolve(),
        glossary=gloss,
        cue_count=len(cues),
        chunk_count=chunk_count,
    )


def sanitize_stem(name: str) -> str:
    """Filesystem-safe stem fragment."""
    cleaned = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE)
    return cleaned.strip("._") or "subtitle"
