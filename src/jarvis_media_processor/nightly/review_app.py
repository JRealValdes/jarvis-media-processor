"""Lightweight Review API + HTML UI for nightly proposals."""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.nightly.decide import (
    ProposalDecisionError,
    accept_proposal,
    reject_proposal,
)
from jarvis_media_processor.nightly.models import ProposalStatus
from jarvis_media_processor.nightly.store import (
    NightlyStore,
    NightlyStoreError,
    default_nightly_state_dir,
)


def _format_bytes(num: int | None) -> str:
    if num is None:
        return "—"
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PiB"


def _layout(title: str, body: str, *, token: str | None = None) -> str:
    token_q = f"?token={html.escape(token)}" if token else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)} · JMP Nightly</title>
  <style>
    :root {{
      --bg: #0f1419;
      --panel: #1a222c;
      --text: #e8eef4;
      --muted: #9aa7b5;
      --accent: #3d9cf0;
      --ok: #3bb273;
      --danger: #e35d6a;
      --border: #2a3542;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
      background: radial-gradient(1200px 600px at 10% -10%, #1b2a3a, var(--bg));
      color: var(--text); min-height: 100vh;
    }}
    header {{
      padding: 1.25rem 1.5rem; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
    }}
    header a {{ color: var(--accent); text-decoration: none; }}
    main {{ max-width: 960px; margin: 0 auto; padding: 1.5rem; }}
    h1 {{ font-size: 1.5rem; margin: 0 0 0.25rem; }}
    .muted {{ color: var(--muted); }}
    .card {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 1.25rem; margin: 1rem 0;
    }}
    .row {{ display: flex; flex-wrap: wrap; gap: 1rem; justify-content: space-between; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 1rem; }}
    button, .btn {{
      appearance: none; border: 0; border-radius: 8px; padding: 0.7rem 1.1rem;
      font-weight: 600; cursor: pointer; text-decoration: none; display: inline-block;
    }}
    .accept {{ background: var(--ok); color: #04140c; }}
    .reject {{ background: var(--danger); color: #fff; }}
    .ghost {{ background: transparent; color: var(--accent); border: 1px solid var(--border); }}
    video {{ width: 100%; border-radius: 8px; background: #000; margin-top: 1rem; }}
    code {{ color: #c5d4e4; }}
    input[type=text] {{
      width: 100%; padding: 0.6rem 0.75rem; border-radius: 8px;
      border: 1px solid var(--border); background: #10161d; color: var(--text);
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <strong>JMP Nightly Review</strong>
      <div class="muted">Compare demos and accept or reject compressions</div>
    </div>
    <a href="/{token_q}">Inbox</a>
  </header>
  <main>{body}</main>
</body>
</html>"""


class _TokenAuthMiddleware(BaseHTTPMiddleware):
    """Optional shared-secret gate for LAN deployments."""

    def __init__(self, app: object, *, expected_token: str | None) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.expected_token = expected_token

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        token: str | None = None
        if self.expected_token:
            provided = (
                request.headers.get("X-JMP-Token")
                or request.query_params.get("token")
                or request.cookies.get("jmp_token")
            )
            if provided != self.expected_token:
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            token = self.expected_token
        request.state.jmp_token = token
        return await call_next(request)


def create_review_app(
    *,
    settings: Settings | None = None,
    store: NightlyStore | None = None,
) -> FastAPI:
    """Build the FastAPI app for nightly proposal review."""
    cfg = settings or get_settings()
    nightly = store or NightlyStore(default_nightly_state_dir(cfg), settings=cfg)
    app = FastAPI(title="JMP Nightly Review", version="0.1.0")
    app.add_middleware(_TokenAuthMiddleware, expected_token=cfg.nightly_ui_token)

    def _token(request: Request) -> str | None:
        return getattr(request.state, "jmp_token", None)

    def _token_query(token: str | None) -> str:
        return f"?token={token}" if token else ""

    @app.get("/api/health")
    def api_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/proposals")
    def api_list(status: str | None = "pending") -> JSONResponse:
        st = ProposalStatus(status) if status else None
        rows = nightly.list_proposals(status=st)
        return JSONResponse(
            [
                {
                    "id": p.id,
                    "asset_id": p.asset_id,
                    "status": p.status.value,
                    "source_path": str(p.source_path),
                    "estimated_saving_bytes": p.estimated_saving_bytes,
                    "actual_saving_bytes": p.actual_saving_bytes,
                    "demo_path": str(p.demo_path) if p.demo_path else None,
                }
                for p in rows
            ]
        )

    @app.post("/api/proposals/{proposal_id}/accept")
    def api_accept(proposal_id: str) -> JSONResponse:
        try:
            record = accept_proposal(nightly, proposal_id)
        except ProposalDecisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"id": record.id, "status": record.status.value})

    @app.post("/api/proposals/{proposal_id}/reject")
    def api_reject(proposal_id: str, reason: str = Form("")) -> JSONResponse:
        try:
            record = reject_proposal(nightly, proposal_id, reason=reason)
        except ProposalDecisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"id": record.id, "status": record.status.value})

    @app.get("/", response_class=HTMLResponse)
    def inbox(request: Request) -> HTMLResponse:
        auth_token = _token(request)
        pending = nightly.list_proposals(status=ProposalStatus.PENDING)
        q = _token_query(auth_token)
        if not pending:
            body = (
                "<h1>Inbox</h1>"
                "<p class='muted'>No pending proposals. Overnight ticks will add up to "
                f"{cfg.nightly_max_pending}.</p>"
            )
            return HTMLResponse(_layout("Inbox", body, token=auth_token))

        cards: list[str] = []
        for proposal in pending:
            saving = proposal.actual_saving_bytes or proposal.estimated_saving_bytes
            cards.append(
                "<div class='card'>"
                f"<div class='row'><div><h2 style='margin:0'>{html.escape(proposal.asset_id)}</h2>"
                f"<div class='muted'><code>{html.escape(str(proposal.source_path))}</code></div>"
                f"</div><div><strong>{html.escape(_format_bytes(saving))}</strong>"
                f"<div class='muted'>saving</div></div></div>"
                f"<div class='actions'><a class='btn ghost' href='/proposals/{proposal.id}{q}'>"
                "Review demo</a></div></div>"
            )
        body = f"<h1>Inbox</h1><p class='muted'>{len(pending)} pending</p>" + "".join(cards)
        return HTMLResponse(_layout("Inbox", body, token=auth_token))

    @app.get("/proposals/{proposal_id}", response_class=HTMLResponse)
    def detail(proposal_id: str, request: Request) -> HTMLResponse:
        auth_token = _token(request)
        try:
            proposal = nightly.load_proposal(proposal_id)
        except NightlyStoreError as exc:
            raise HTTPException(status_code=404, detail="Proposal not found") from exc
        q = _token_query(auth_token)
        saving = proposal.actual_saving_bytes or proposal.estimated_saving_bytes
        if proposal.demo_path and Path(proposal.demo_path).is_file():
            video = (
                f"<video controls preload='metadata' "
                f"src='/proposals/{proposal.id}/demo{q}'></video>"
            )
        else:
            video = "<p class='muted'>Demo file not available.</p>"

        reject_form = (
            f"<form method='post' action='/proposals/{proposal.id}/reject{q}' "
            "style='flex:1'>"
            "<input type='text' name='reason' placeholder='Optional reject reason'/>"
            "<div class='actions'><button class='reject' type='submit'>Reject</button></div>"
            "</form>"
        )
        accept_form = (
            f"<form method='post' action='/proposals/{proposal.id}/accept{q}' "
            "onsubmit=\"return confirm('Replace the original library file with the "
            "compressed version?');\">"
            "<button class='accept' type='submit'>Accept &amp; replace original</button>"
            "</form>"
        )
        body = (
            f"<h1>{html.escape(proposal.asset_id)}</h1>"
            f"<p class='muted'>Status: <code>{proposal.status.value}</code> · "
            f"Saving {_format_bytes(saving)}</p>"
            f"<p><code>{html.escape(str(proposal.source_path))}</code></p>"
            f"{video}"
            f"<div class='actions'>{accept_form}{reject_form}</div>"
            f"<p><a class='btn ghost' href='/{q}'>Back to inbox</a></p>"
        )
        return HTMLResponse(_layout(proposal.asset_id, body, token=auth_token))

    @app.get("/proposals/{proposal_id}/demo")
    def demo_file(proposal_id: str) -> FileResponse:
        try:
            proposal = nightly.load_proposal(proposal_id)
        except NightlyStoreError as exc:
            raise HTTPException(status_code=404, detail="Proposal not found") from exc
        if proposal.demo_path is None or not Path(proposal.demo_path).is_file():
            raise HTTPException(status_code=404, detail="Demo not found")
        return FileResponse(proposal.demo_path, media_type="video/mp4")

    @app.post("/proposals/{proposal_id}/accept")
    def form_accept(proposal_id: str, request: Request) -> RedirectResponse:
        try:
            accept_proposal(nightly, proposal_id)
        except ProposalDecisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=f"/{_token_query(_token(request))}", status_code=303)

    @app.post("/proposals/{proposal_id}/reject")
    def form_reject(
        proposal_id: str,
        request: Request,
        reason: str = Form(""),
    ) -> RedirectResponse:
        try:
            reject_proposal(nightly, proposal_id, reason=reason)
        except ProposalDecisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=f"/{_token_query(_token(request))}", status_code=303)

    return app
