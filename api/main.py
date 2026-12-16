import os

from celery import Celery
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

app = FastAPI()
TEXT = "harbour smoke test"


class Doc(BaseModel):
    text: str


def queue():
    url = os.environ.get("REDIS_URL")
    if not url:
        raise RuntimeError("REDIS_URL is not set")
    return Celery("ingest", broker=url, backend=url)  # same broker and result backend as the worker


@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"


@app.post("/ingest")
def ingest(doc: Doc):
    try:
        return {"task_id": queue().send_task("tasks.ingest", args=[doc.text]).id}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/smoke")
def smoke():
    try:
        result = queue().send_task("tasks.ingest", args=[TEXT]).get(timeout=20)  # blocks: a sync def runs in a thread
    except Exception as exc:  # includes celery's TimeoutError when no worker answers
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return {"ok": result["nearest"] == TEXT, "store": "qdrant", "embedder": result["embedder"], "chat": "none", "dims": result["dims"], "nearest": result["nearest"]}
