from functools import lru_cache
import html
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any

import httpx
import yt_dlp

from metadata import get_ytdlp_cookie_opt, sanitize_ytdlp_error, validate_outbound_redirect

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
MAX_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", "1800"))
_WHISPER_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _get_whisper_model():
    try:
        import whisper
    except ImportError as exc:
        raise ValueError(
            "Audio transcription requires openai-whisper, which is not installed in this environment."
        ) from exc
    return whisper.load_model(WHISPER_MODEL_NAME)


def _pick_english_caption_tracks(info: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("subtitles", "automatic_captions"):
        tracks_map = info.get(key) or {}
        for lang in ("en", "en-orig", "en-US", "en-GB"):
            if lang in tracks_map and tracks_map[lang]:
                return tracks_map[lang]
        for lang, tracks in tracks_map.items():
            if str(lang).lower().startswith("en") and tracks:
                return tracks
    return []


def _parse_json3_captions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for event in payload.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        if not text:
            continue
        start_ms = event.get("tStartMs", 0)
        dur_ms = event.get("dDurationMs", 0)
        start_s = round(start_ms / 1000.0, 2)
        end_s = round((start_ms + dur_ms) / 1000.0, 2) if dur_ms else start_s
        segments.append({"start": start_s, "end": max(start_s, end_s), "text": text})
    return segments


def _vtt_time_to_seconds(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return 0.0


def _parse_vtt_captions(vtt_text: str) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    blocks = re.split(r"\r?\n\r?\n", vtt_text)
    last_text = ""
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        time_line = next((ln for ln in lines if "-->" in ln), None)
        if not time_line:
            continue
        times = time_line.split("-->")
        start_s = _vtt_time_to_seconds(times[0].split()[0])
        end_s = _vtt_time_to_seconds(times[1].split()[0])
        idx = lines.index(time_line)
        raw_text = " ".join(lines[idx + 1 :])
        cleaned = html.unescape(re.sub(r"<[^>]+>", "", raw_text))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned or cleaned == last_text:
            continue
        last_text = cleaned
        segments.append({"start": round(start_s, 2), "end": round(end_s, 2), "text": cleaned})
    return segments


def _try_fetch_captions(info: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not info:
        return []
    tracks = _pick_english_caption_tracks(info)
    if not tracks:
        return []

    by_ext = {t.get("ext"): t.get("url") for t in tracks if t.get("url")}
    try:
        with httpx.Client(
            timeout=10.0,
            follow_redirects=True,
            event_hooks={"response": [validate_outbound_redirect]},
        ) as client:
            if "json3" in by_ext:
                resp = client.get(by_ext["json3"])
                if resp.status_code == 200:
                    segs = _parse_json3_captions(resp.json())
                    if segs:
                        return segs
            if "vtt" in by_ext:
                resp = client.get(by_ext["vtt"])
                if resp.status_code == 200:
                    segs = _parse_vtt_captions(resp.text)
                    if segs:
                        return segs
    except Exception:
        return []
    return []


def get_timestamped_transcript(
    url: str,
    ytdlp_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Retrieve timestamped transcript. Uses platform captions first when available
    (fast & zero compute), otherwise downloads audio to a temp directory and runs Whisper.
    """
    caption_segments = _try_fetch_captions(ytdlp_info)
    if caption_segments:
        full_text = " ".join(s["text"] for s in caption_segments).strip()
        return {
            "full_text": full_text,
            "segments": caption_segments,
            "source": "captions",
        }

    duration = (ytdlp_info or {}).get("duration")
    if duration is not None and float(duration) > MAX_VIDEO_DURATION_SECONDS:
        raise ValueError(
            f"Video duration ({int(duration)}s) exceeds the {MAX_VIDEO_DURATION_SECONDS}s limit for audio transcription."
        )

    with tempfile.TemporaryDirectory(prefix="creator_rag_") as tmp_dir:
        out_template = str(Path(tmp_dir) / "audio.%(ext)s")
        ydl_opts: dict[str, Any] = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            **get_ytdlp_cookie_opt(),
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            try:
                info = ydl.extract_info(url, download=True)
            except Exception as exc:
                raise ValueError(sanitize_ytdlp_error(exc, "video")) from exc
            downloaded_file = ydl.prepare_filename(info)

        if not os.path.exists(downloaded_file):
            candidates = list(Path(tmp_dir).glob("audio.*"))
            if not candidates:
                raise RuntimeError(f"Audio download failed for {url}")
            downloaded_file = str(candidates[0])

        with _WHISPER_LOCK:
            import torch
            model = _get_whisper_model()
            result = model.transcribe(downloaded_file, fp16=torch.cuda.is_available())

    segments = [
        {
            "start": round(float(seg.get("start", 0.0)), 2),
            "end": round(float(seg.get("end", 0.0)), 2),
            "text": (seg.get("text") or "").strip(),
        }
        for seg in result.get("segments", [])
        if (seg.get("text") or "").strip()
    ]
    full_text = (result.get("text") or "").strip()
    if not full_text and segments:
        full_text = " ".join(s["text"] for s in segments)

    return {
        "full_text": full_text,
        "segments": segments,
        "source": "whisper",
    }


def get_transcript(url: str) -> str:
    return get_timestamped_transcript(url)["full_text"]
