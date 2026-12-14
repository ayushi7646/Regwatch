from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(include_in_schema=False)
_INDEX = Path(__file__).resolve().parents[1] / "static" / "index.html"


@router.get("/")
async def index() -> FileResponse:
    """The web UI: a static page. It calls the same authenticated API, so it holds no secrets."""
    return FileResponse(_INDEX, media_type="text/html; charset=utf-8")
