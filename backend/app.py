import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import os
import threading
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from chroma_db import collection, load_video_store
from compare import compare_videos
from embedder import get_embedder
from ingest import ingest_video, update_video_metrics
from models import ChatRequest, UpdateMetricsRequest, VideoRequest
from rag import ask_question, get_thread_messages, stream_question

MAX_INGEST_PER_MIN = int(os.getenv("MAX_INGEST_PER_MIN", "15"))
MAX_CHAT_PER_MIN = int(os.getenv("MAX_CHAT_PER_MIN", "60"))
_INGEST_SEMAPHORE = asyncio.Semaphore(2)


class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            bucket = self._hits[key]
            while bucket and now - bucket[0] > window_seconds:
                bucket.popleft()
            if len(bucket) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a moment before retrying.",
                )
            bucket.append(now)


_rate_limiter = SlidingWindowRateLimiter()


def _client_key(request: Request, scope: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{scope}:{host}"


def limit_ingest(request: Request) -> None:
    _rate_limiter.check(_client_key(request, "ingest"), MAX_INGEST_PER_MIN)


def limit_chat(request: Request) -> None:
    _rate_limiter.check(_client_key(request, "chat"), MAX_CHAT_PER_MIN)


def _sanitize_error_message(exc: Exception) -> str:
    msg = str(exc)
    for env_key in ("COOKIES_FILE", "GEMINI_API_KEY", "CHROMA_DB_PATH"):
        val = os.getenv(env_key, "").strip()
        if val:
            msg = msg.replace(val, f"[{env_key}]")
    return msg[:300]


def _parse_cors_origins() -> list[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        (
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:4173,http://127.0.0.1:4173,"
            "https://creator-rag-chatbot-two.vercel.app"
        ),
    ).strip()
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm local E5 embedding model so first user query avoids ~1.5s cold load.
    await asyncio.to_thread(get_embedder)
    yield


app = FastAPI(title="Creator RAG Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_origin_regex=r"^https://creator-rag-chatbot.*\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"status": "ok", "message": "Creator RAG Chatbot API Running"}


@app.get("/videos")
def get_videos():
    store = load_video_store()
    video_a = store.get("A")
    video_b = store.get("B")
    return {
        "video_a": {k: v for k, v in video_a.items() if k != "chunks"} if video_a else None,
        "video_b": {k: v for k, v in video_b.items() if k != "chunks"} if video_b else None,
    }


async def _ingest_labeled(url: str, video_id: str) -> dict:
    try:
        return await asyncio.to_thread(ingest_video, url.strip(), video_id)
    except ValueError as exc:
        raise ValueError(f"Video {video_id}: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Video {video_id}: {exc}") from exc


@app.post("/process-videos", dependencies=[Depends(limit_ingest)])
async def process_videos(request: VideoRequest):
    try:
        async with _INGEST_SEMAPHORE:
            result_a, result_b = await asyncio.gather(
                _ingest_labeled(request.video_a_url, "A"),
                _ingest_labeled(request.video_b_url, "B"),
            )
        return {
            "message": "Videos processed successfully",
            "video_a": result_a,
            "video_b": result_b,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_sanitize_error_message(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process videos: {_sanitize_error_message(exc)}",
        ) from exc


@app.patch("/videos/metrics", dependencies=[Depends(limit_ingest)])
def patch_video_metrics(request: UpdateMetricsRequest):
    try:
        updated = update_video_metrics(
            request.video_id,
            request.model_dump(exclude={"video_id"}, exclude_none=True),
        )
        return {"video": updated}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=_sanitize_error_message(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_sanitize_error_message(exc)) from exc


@app.post("/chat", dependencies=[Depends(limit_chat)])
def chat(request: ChatRequest):
    return ask_question(request.question, thread_id=request.thread_id)


@app.post("/chat/stream", dependencies=[Depends(limit_chat)])
def chat_stream(request: ChatRequest):
    def event_generator():
        for event in stream_question(request.question, thread_id=request.thread_id):
            event_name = event["type"]
            payload = json.dumps(event, ensure_ascii=False)
            yield f"event: {event_name}\ndata: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/chat/history/{thread_id}")
def chat_history(thread_id: str):
    import re

    clean_tid = thread_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", clean_tid):
        raise HTTPException(status_code=422, detail="Invalid thread_id format.")
    msgs = get_thread_messages(clean_tid)
    serialized = [
        {
            "role": "User" if m.type == "human" else "Assistant",
            "content": str(m.content),
        }
        for m in msgs
    ]
    return {"thread_id": clean_tid, "messages": serialized}


@app.get("/compare", dependencies=[Depends(limit_chat)])
def compare():
    return compare_videos()


@app.get("/transcript/{video_id}")
def get_transcript(video_id: str):
    vid = video_id.upper()
    if vid not in ("A", "B"):
        raise HTTPException(status_code=400, detail="video_id must be A or B")

    store = load_video_store()
    stored_video = store.get(vid)
    if stored_video and stored_video.get("chunks"):
        chunks = stored_video["chunks"]
        transcript = "\n\n".join(
            f"[{c['timestamp_label']}] {c['text']}" for c in chunks
        )
        return {"video_id": vid, "transcript": transcript, "chunks": chunks}

    result = collection.get(where={"video_id": vid})
    docs = result.get("documents") or []
    metas = result.get("metadatas") or []
    paired = sorted(zip(metas, docs), key=lambda pair: int(pair[0].get("chunk_id", 0)))
    chunks = [
        {
            "chunk_id": int(meta.get("chunk_id", idx)),
            "timestamp_label": meta.get("timestamp_label", "00:00"),
            "is_hook": bool(meta.get("is_hook", False)),
            "text": doc,
        }
        for idx, (meta, doc) in enumerate(paired)
    ]
    transcript = "\n\n".join(
        f"[{c['timestamp_label']}] {c['text']}" for c in chunks
    )
    return {"video_id": vid, "transcript": transcript, "chunks": chunks}
