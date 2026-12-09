"""The dashboard: one static page, no framework.

Gradio (grabette's dashboard) is too heavy for the 512 MB Pi Zero 2W, so this is
a single HTML file with plain JavaScript polling the JSON API, like gripette's
status page. Pages are tabs inside it (#overview, #episodes, #network).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(tags=["ui"])

_STATIC = Path(__file__).resolve().parent.parent.parent / "static"
_DASHBOARD = _STATIC / "dashboard.html"
# The grabette dashboard's typefaces (Source Sans Pro, IBM Plex Mono — OFL, see
# static/fonts/OFL.txt), bundled: the casquette is often on a network without
# internet, and a webfont that fails to load falls back to another look.
_FONTS = {p.name: p for p in (_STATIC / "fonts").glob("*.woff2")}


@router.get("/", include_in_schema=False)
def dashboard():
    # no-cache: the page is tiny, and a stale copy after an update would talk
    # to endpoints that changed under it.
    return FileResponse(_DASHBOARD, media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


@router.get("/static/fonts/{name}", include_in_schema=False)
def font(name: str):
    path = _FONTS.get(name)  # whitelist: never a path built from the request
    if path is None:
        raise HTTPException(404)
    # Never change under the same name: cached for good, so the Pi serves the
    # ~280 KB once per browser rather than on every visit.
    return FileResponse(path, media_type="font/woff2",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
