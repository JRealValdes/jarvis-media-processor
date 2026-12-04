"""PGS palette carry-forward patch lifecycle."""

from __future__ import annotations

from jarvis_media_processor.subtitles.pgs_ocr import _palette_carryforward_enabled


def test_palette_carryforward_context_restores_pgsrip_hooks() -> None:
    import pgsrip.api as pgs_api
    import pgsrip.formats.pgs as pgs

    original_api = pgs_api.read_items
    original_first = pgs.first_image
    original_pgs_read = pgs.read_items
    with _palette_carryforward_enabled():
        assert pgs_api.read_items is not original_api
        assert pgs.first_image is not original_first
        assert pgs.read_items is not original_pgs_read
    assert pgs_api.read_items is original_api
    assert pgs.first_image is original_first
    assert pgs.read_items is original_pgs_read
