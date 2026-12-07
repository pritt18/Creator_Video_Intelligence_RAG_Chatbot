import json
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

CHROMA_DIR = Path(os.getenv("CHROMA_DB_PATH", Path(__file__).resolve().parent / "chroma_db"))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
METADATA_STORE_PATH = CHROMA_DIR / "videos_meta.json"
COLLECTION_NAME = "creator_videos_v2"

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR),
    settings=Settings(anonymized_telemetry=False),
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def load_video_store() -> dict[str, Any]:
    if not METADATA_STORE_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_video_metadata(video_id: str, data: dict[str, Any]) -> None:
    store = load_video_store()
    store[video_id] = data
    METADATA_STORE_PATH.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")


def get_stored_video(video_id: str) -> dict[str, Any] | None:
    return load_video_store().get(video_id)
