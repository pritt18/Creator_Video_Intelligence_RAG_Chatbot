from functools import lru_cache
import os
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")


class E5Embeddings(Embeddings):
    """LangChain Embeddings adapter using local intfloat/e5-small-v2."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model = self._load_model(model_name)

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_model(model_name: str) -> SentenceTransformer:
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"passage: {t}" for t in texts]
        vectors = self._model.encode(prefixed, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(f"query: {text}", normalize_embeddings=True)
        return vector.tolist()


@lru_cache(maxsize=1)
def get_embedder() -> E5Embeddings:
    return E5Embeddings()


def format_timestamp(seconds: float | int | None) -> str:
    if seconds is None:
        return "00:00"
    total_sec = max(0, int(round(float(seconds))))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def extract_hook_text(segments: list[dict[str, Any]], full_text: str, window_seconds: float = 5.0) -> str:
    """Return transcript spoken within the first 5 seconds (or opening sentence fallback)."""
    if segments:
        hook_parts = [
            seg["text"].strip()
            for seg in segments
            if float(seg.get("start", 0.0)) < window_seconds and seg.get("text", "").strip()
        ]
        if hook_parts:
            return " ".join(hook_parts).strip()
        first_text = segments[0].get("text", "").strip()
        if first_text:
            return first_text
    cleaned = (full_text or "").strip()
    if not cleaned:
        return "No spoken hook detected."
    return cleaned[:180].strip()


def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_text(text)


def chunk_transcript_segments(
    segments: list[dict[str, Any]],
    full_text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """
    Split transcript into overlapping chunks while preserving timestamps and
    guaranteeing Chunk 0 captures the opening hook (0-5s+).
    """
    if not segments:
        raw_text = (full_text or "").strip() or "[No spoken dialogue detected in video audio]"
        raw_chunks = chunk_text(raw_text) or [raw_text]
        return [
            {
                "chunk_id": idx,
                "text": chunk,
                "start_time": 0.0,
                "end_time": 5.0 if idx == 0 else 0.0,
                "timestamp_label": "00:00 - 00:05" if idx == 0 else "00:00",
                "is_hook": idx == 0,
            }
            for idx, chunk in enumerate(raw_chunks)
        ]

    # Build character-offset -> timestamp index so RecursiveCharacterTextSplitter chunks map back accurately.
    annotated_segments: list[tuple[int, int, float, float, str]] = []
    pieces: list[str] = []
    cursor = 0
    for seg in segments:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        if pieces:
            cursor += 1  # space separator
        start_char = cursor
        end_char = cursor + len(seg_text)
        annotated_segments.append((start_char, end_char, start, end, seg_text))
        pieces.append(seg_text)
        cursor = end_char

    joined = " ".join(pieces).strip()
    if not joined:
        return chunk_transcript_segments([], full_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = splitter.create_documents([joined])

    chunks: list[dict[str, Any]] = []
    search_from = 0
    for idx, doc in enumerate(split_docs):
        chunk_body = doc.page_content.strip()
        pos = joined.find(chunk_body, max(0, search_from - chunk_overlap - 20))
        if pos == -1:
            pos = joined.find(chunk_body)
        if pos != -1:
            search_from = pos + len(chunk_body)
            c_start = pos
            c_end = pos + len(chunk_body)
            overlapping = [
                seg for seg in annotated_segments if seg[1] > c_start and seg[0] < c_end
            ]
            t_start = overlapping[0][2] if overlapping else 0.0
            t_end = overlapping[-1][3] if overlapping else t_start
        else:
            t_start, t_end = 0.0, 0.0

        chunks.append(
            {
                "chunk_id": idx,
                "text": chunk_body,
                "start_time": round(t_start, 2),
                "end_time": round(t_end, 2),
                "timestamp_label": f"{format_timestamp(t_start)} - {format_timestamp(t_end)}",
                "is_hook": idx == 0 or t_start < 5.0,
            }
        )

    return chunks
