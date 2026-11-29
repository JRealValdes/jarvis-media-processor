"""Optional notifications when a nightly proposal is ready."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.nightly.models import ProposalRecord

logger = logging.getLogger(__name__)


def build_proposal_ready_payload(
    proposal: ProposalRecord,
    *,
    review_base_url: str | None = None,
) -> dict[str, Any]:
    """JSON-serializable payload for webhooks / logs."""
    link = None
    if review_base_url:
        link = f"{review_base_url.rstrip('/')}/proposals/{proposal.id}"
    return {
        "event": "nightly.proposal_ready",
        "proposal_id": proposal.id,
        "asset_id": proposal.asset_id,
        "source_path": str(proposal.source_path),
        "estimated_saving_bytes": proposal.estimated_saving_bytes,
        "actual_saving_bytes": proposal.actual_saving_bytes,
        "demo_path": str(proposal.demo_path) if proposal.demo_path else None,
        "review_url": link,
    }


def notify_proposal_ready(
    proposal: ProposalRecord,
    *,
    settings: Settings | None = None,
    review_base_url: str | None = None,
) -> bool:
    """Log and optionally POST a webhook. Returns True if webhook succeeded or unused."""
    cfg = settings or get_settings()
    base = review_base_url
    if base is None and cfg.nightly_ui_host:
        base = f"http://{cfg.nightly_ui_host}:{cfg.nightly_ui_port}"
    payload = build_proposal_ready_payload(proposal, review_base_url=base)
    logger.info(
        "nightly.notify.proposal_ready proposal_id=%s asset_id=%s review_url=%s",
        proposal.id,
        proposal.asset_id,
        payload.get("review_url"),
    )

    url = cfg.nightly_notify_webhook_url
    if not url:
        return True

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            status = getattr(response, "status", 200)
            logger.info("nightly.notify.webhook status=%s url=%s", status, url)
            return 200 <= int(status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("nightly.notify.webhook_failed url=%s error=%s", url, exc)
        return False
