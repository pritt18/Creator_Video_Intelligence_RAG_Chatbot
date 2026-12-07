from typing import Any

from chroma_db import collection, get_stored_video, save_video_metadata
from embedder import chunk_transcript_segments, extract_hook_text, get_embedder
from metadata import compute_engagement_rate, extract_video_info
from whisper_transcript import get_timestamped_transcript


def _build_chroma_metadata(video_id: str, meta: dict[str, Any], chunk: dict[str, Any]) -> dict[str, Any]:
    """Build Chroma-safe scalar metadata (Chroma rejects None and list values)."""
    return {
        "video_id": video_id,
        "chunk_id": int(chunk["chunk_id"]),
        "start_time": float(chunk["start_time"]),
        "end_time": float(chunk["end_time"]),
        "timestamp_label": str(chunk["timestamp_label"]),
        "is_hook": bool(chunk["is_hook"]),
        "platform": str(meta.get("platform") or ""),
        "url": str(meta.get("url") or ""),
        "title": str(meta.get("title") or ""),
        "creator": str(meta.get("creator") or ""),
        "follower_count": int(meta["follower_count"]) if meta.get("follower_count") is not None else -1,
        "views": int(meta["views"]) if meta.get("views") is not None else -1,
        "likes": int(meta["likes"]) if meta.get("likes") is not None else -1,
        "comments": int(meta["comments"]) if meta.get("comments") is not None else -1,
        "engagement_rate": float(meta.get("engagement_rate") or 0.0),
        "hashtags": ", ".join(meta.get("hashtags") or []),
        "duration": float(meta["duration"]) if meta.get("duration") is not None else 0.0,
        "upload_date": str(meta.get("upload_date") or ""),
    }


def ingest_video(url: str, video_id: str) -> dict[str, Any]:
    if video_id not in ("A", "B"):
        raise ValueError("video_id must be 'A' or 'B'")

    _, video_metadata, raw_info = extract_video_info(url)
    transcript_data = get_timestamped_transcript(video_metadata["url"], ytdlp_info=raw_info)

    full_text = transcript_data["full_text"]
    segments = transcript_data["segments"]
    if video_metadata.get("duration") is None and segments:
        last_end = max(float(seg.get("end", 0.0)) for seg in segments)
        if last_end > 0:
            video_metadata["duration"] = round(last_end, 1)
    hook_text = extract_hook_text(segments, full_text, window_seconds=5.0)
    chunks = chunk_transcript_segments(segments, full_text)

    embedder = get_embedder()
    documents = [c["text"] for c in chunks]
    embeddings = embedder.embed_documents(documents)
    ids = [f"{video_id}_{c['chunk_id']}" for c in chunks]
    metadatas = [_build_chroma_metadata(video_id, video_metadata, c) for c in chunks]

    existing = collection.get(where={"video_id": video_id}, include=[])
    old_ids = set(existing.get("ids") or [])

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )

    stale_ids = list(old_ids - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    stored_record = {
        "video_id": video_id,
        **video_metadata,
        "hook_text": hook_text,
        "transcript_source": transcript_data["source"],
        "chunks_stored": len(chunks),
        "chunks": chunks,
    }
    save_video_metadata(video_id, stored_record)

    return {
        key: val
        for key, val in stored_record.items()
        if key != "chunks"
    }


def update_video_metrics(video_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    stored = get_stored_video(video_id)
    if not stored:
        raise ValueError(f"Video {video_id} has not been processed yet.")

    for field in ("views", "likes", "comments", "follower_count", "creator", "title"):
        if updates.get(field) is not None:
            stored[field] = updates[field]

    stored["engagement_rate"] = compute_engagement_rate(
        likes=stored.get("likes"),
        comments=stored.get("comments"),
        views=stored.get("views"),
    )

    missing = []
    for field in ("views", "likes", "comments", "follower_count"):
        if stored.get(field) is None:
            missing.append(field)
    stored["missing_metrics"] = missing

    save_video_metadata(video_id, stored)

    chunks = stored.get("chunks") or []
    if chunks:
        ids = [f"{video_id}_{c['chunk_id']}" for c in chunks]
        metadatas = [_build_chroma_metadata(video_id, stored, c) for c in chunks]
        collection.update(ids=ids, metadatas=metadatas)

    return {key: val for key, val in stored.items() if key != "chunks"}
