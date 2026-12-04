"""Subtitle extract, LLM translate, and softsub remux helpers."""

from jarvis_media_processor.subtitles.chunk import ChunkConfigError, chunk_cues
from jarvis_media_processor.subtitles.extract import (
    build_extract_subtitle_command,
    extract_subtitle_srt,
)
from jarvis_media_processor.subtitles.pipeline import (
    SubtitleTranslateJobResult,
    default_output_media_path,
    default_output_srt_path,
    is_video_path,
    iter_video_files,
    translate_media_subtitles,
)
from jarvis_media_processor.subtitles.select import (
    SubtitleStreamSelectError,
    is_text_subtitle_codec,
    resolve_subtitle_stream_index,
    subtitle_streams,
)
from jarvis_media_processor.subtitles.srt import (
    SrtCue,
    SrtParseError,
    apply_translations,
    format_srt,
    parse_srt,
    parse_srt_file,
    write_srt_file,
)
from jarvis_media_processor.subtitles.translate import (
    OpenAITranslator,
    SubtitleTranslateError,
    TranslateResult,
    TranslatorClient,
    load_glossary_file,
    merge_glossaries,
    resolve_openai_api_key,
    translate_srt_cues,
    translate_srt_file,
    write_glossary_file,
)

__all__ = [
    "ChunkConfigError",
    "OpenAITranslator",
    "SrtCue",
    "SrtParseError",
    "SubtitleStreamSelectError",
    "SubtitleTranslateError",
    "SubtitleTranslateJobResult",
    "TranslateResult",
    "TranslatorClient",
    "apply_translations",
    "build_extract_subtitle_command",
    "chunk_cues",
    "default_output_media_path",
    "default_output_srt_path",
    "extract_subtitle_srt",
    "format_srt",
    "is_text_subtitle_codec",
    "is_video_path",
    "iter_video_files",
    "load_glossary_file",
    "merge_glossaries",
    "parse_srt",
    "parse_srt_file",
    "resolve_openai_api_key",
    "resolve_subtitle_stream_index",
    "subtitle_streams",
    "translate_media_subtitles",
    "translate_srt_cues",
    "translate_srt_file",
    "write_glossary_file",
    "write_srt_file",
]
