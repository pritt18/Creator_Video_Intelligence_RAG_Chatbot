from datetime import datetime, timezone
import html
import ipaddress
import os
from pathlib import Path
import re
import socket
from typing import Any
from urllib.parse import urlparse

import httpx
from yt_dlp import YoutubeDL

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

ALLOWED_CAPTION_HOSTS = (
    "youtube.com",
    "youtu.be",
    "googlevideo.com",
    "ytimg.com",
)


def _is_disallowed_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        pass

    try:
        for info in socket.getaddrinfo(host, None):
            resolved = info[4][0].split("%")[0]
            ip = ipaddress.ip_address(resolved)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return True
    except OSError:
        # DNS resolution failure will be caught cleanly by the HTTP client itself.
        return False
    return False


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def validate_public_url(url: str) -> tuple[str, str]:
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Please provide a valid YouTube or Instagram Reel URL.")
    if len(raw) > 500:
        raise ValueError("URL exceeds maximum allowed length.")
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme '{parsed.scheme}'. Please provide an http(s) YouTube or Instagram Reel URL."
        )
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Invalid URL host.")

    if _host_matches(host, "youtube.com") or _host_matches(host, "youtu.be"):
        platform = "youtube"
    elif _host_matches(host, "instagram.com"):
        platform = "instagram"
    else:
        raise ValueError(
            "Unsupported URL host. Please provide a valid YouTube or Instagram Reel URL."
        )

    if _is_disallowed_ip(host):
        raise ValueError("Target host resolves to a restricted network address.")

    return platform, raw


def detect_platform(url: str) -> str:
    platform, _ = validate_public_url(url)
    return platform


def validate_outbound_redirect(response: httpx.Response) -> None:
    """Block redirects to non-HTTPS/private/internal targets or non-allowlisted hosts."""
    if not response.is_redirect:
        return
    location = response.headers.get("location", "")
    if not location:
        return
    target = response.url.join(location)
    scheme = (target.scheme or "").lower()
    host = (target.host or "").lower()
    if scheme not in ("http", "https") or not host:
        raise ValueError("Blocked unsafe redirect target.")
    allowed = any(
        _host_matches(host, d)
        for d in ("instagram.com", "cdninstagram.com", "fbcdn.net", *ALLOWED_CAPTION_HOSTS)
    )
    if not allowed or _is_disallowed_ip(host):
        raise ValueError("Blocked redirect to unapproved or restricted host.")


def _is_valid_netscape_cookies_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.is_symlink():
            return False
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False

    has_header = False
    has_cookie_row = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# Netscape HTTP Cookie File") or stripped.startswith("# HTTP Cookie File"):
            has_header = True
            continue
        if stripped.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 7:
            has_cookie_row = True
            break
    return has_header or has_cookie_row


def get_ytdlp_cookie_opt() -> dict[str, Any]:
    cookie_path = os.getenv("COOKIES_FILE", "").strip()
    if not cookie_path:
        return {}
    path = Path(cookie_path)
    if not _is_valid_netscape_cookies_file(path):
        raise ValueError(
            "Configured COOKIES_FILE is missing, unreadable, or not in valid Netscape cookie format."
        )
    return {"cookiefile": str(path)}


def sanitize_ytdlp_error(exc: Exception, platform: str) -> str:
    raw = str(exc)
    cookie_path = os.getenv("COOKIES_FILE", "").strip()
    if cookie_path:
        raw = raw.replace(cookie_path, "[COOKIES_FILE]")
    lower = raw.lower()

    if platform == "instagram":
        if any(hint in lower for hint in ("login required", "empty media response", "cookies")):
            if cookie_path:
                return (
                    "Instagram rejected authentication (cookies may be expired or invalid) or the Reel is private. "
                    "Refresh COOKIES_FILE with a valid session or use a publicly accessible video."
                )
            return (
                "Instagram restricted unauthenticated access for this Reel. "
                "Configure COOKIES_FILE in backend/.env with a valid Netscape cookies file to inspect restricted Reels."
            )
        if "rate-limit" in lower or "429" in lower:
            return "Instagram rate-limited this request. Please retry later."
        if "no video formats" in lower or "not a video" in lower:
            return "This Instagram URL does not contain a downloadable video or Reel."
        if "private" in lower or "unavailable" in lower or "404" in lower:
            return "This Instagram post is private, deleted, or unavailable."

    if "no video formats" in lower or "unsupported url" in lower:
        return "This URL does not contain a supported downloadable video stream."
    if "sign in to confirm" in lower or "429" in lower:
        return "Platform temporarily rate-limited or blocked automated extraction for this URL."
    return f"Unable to extract {platform} video metadata."


def compute_engagement_rate(
    likes: int | None,
    comments: int | None,
    views: int | None,
) -> float:
    if not views or views <= 0:
        return 0.0
    safe_likes = max(0, int(likes or 0))
    safe_comments = max(0, int(comments or 0))
    return round(((safe_likes + safe_comments) / views) * 100, 2)


def extract_hashtags(
    title: str | None = None,
    description: str | None = None,
    raw_tags: list[str] | None = None,
) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    for text in (title or "", description or ""):
        for match in re.findall(r"#([A-Za-z0-9_]+)", text):
            tag = f"#{match}"
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(tag)

    for raw in raw_tags or []:
        cleaned = str(raw).strip().lstrip("#")
        if cleaned and " " not in cleaned:
            tag = f"#{cleaned}"
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(tag)

    return ordered[:20]


def _parse_compact_number(token: str) -> int | None:
    if not token:
        return None
    cleaned = token.strip().replace(",", "").upper()
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    try:
        if cleaned[-1] in multipliers:
            return int(float(cleaned[:-1]) * multipliers[cleaned[-1]])
        return int(float(cleaned))
    except (ValueError, IndexError):
        return None


def _fetch_instagram_meta_fallback(url: str, username: str | None = None) -> dict[str, Any]:
    """Best-effort public HTML meta-tag fallback for Instagram Reels & creator profile."""
    extra: dict[str, Any] = {}
    try:
        with httpx.Client(
            headers=BROWSER_HEADERS,
            follow_redirects=True,
            timeout=8.0,
            event_hooks={"response": [validate_outbound_redirect]},
        ) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                body = resp.text
                meta_match = re.search(
                    r'<meta[^>]+(?:property="og:description"|name="description")[^>]+content="([^"]+)"',
                    body,
                    re.IGNORECASE,
                )
                if meta_match:
                    desc = html.unescape(meta_match.group(1))
                    likes_m = re.search(r"([\d.,]+[KMBkmb]?)\s+likes?", desc)
                    comments_m = re.search(r"([\d.,]+[KMBkmb]?)\s+comments?", desc)
                    views_m = re.search(r"([\d.,]+[KMBkmb]?)\s+(?:views|plays)", desc, re.IGNORECASE)
                    creator_m = re.search(r"-\s*([A-Za-z0-9_.]+)\s+on\s+", desc)
                    if likes_m:
                        extra["likes"] = _parse_compact_number(likes_m.group(1))
                    if comments_m:
                        extra["comments"] = _parse_compact_number(comments_m.group(1))
                    if views_m:
                        extra["views"] = _parse_compact_number(views_m.group(1))
                    if creator_m:
                        extra["creator_handle"] = creator_m.group(1)

                thumb_m = re.search(
                    r'<meta[^>]+property="og:image"[^>]+content="([^"]+)"',
                    body,
                    re.IGNORECASE,
                )
                if thumb_m:
                    extra["thumbnail"] = html.unescape(thumb_m.group(1))

            handle = username or extra.get("creator_handle")
            if handle:
                clean_handle = str(handle).lstrip("@").strip()
                if re.fullmatch(r"[A-Za-z0-9._]{1,30}", clean_handle):
                    prof = client.get(f"https://www.instagram.com/{clean_handle}/")
                    if prof.status_code == 200:
                        prof_m = re.search(
                            r'<meta[^>]+(?:name="description"|property="og:description")[^>]+content="([^"]+)"',
                            prof.text,
                            re.IGNORECASE,
                        )
                        if prof_m:
                            prof_desc = html.unescape(prof_m.group(1))
                            foll_m = re.search(r"([\d.,]+[KMBkmb]?)\s+Followers", prof_desc, re.IGNORECASE)
                            if foll_m:
                                extra["follower_count"] = _parse_compact_number(foll_m.group(1))
    except Exception:
        pass
    return extra


def _format_upload_date(info: dict[str, Any]) -> str:
    raw = info.get("upload_date")
    if raw:
        return str(raw)
    ts = info.get("timestamp")
    if ts:
        try:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y%m%d")
        except Exception:
            pass
    return ""


def extract_video_info(url: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Extract normalized video metadata and raw yt-dlp info dictionary in a single pass."""
    platform, clean_url = validate_public_url(url)

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
        **get_ytdlp_cookie_opt(),
    }

    with YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(clean_url, download=False)
        except Exception as exc:
            raise ValueError(sanitize_ytdlp_error(exc, platform)) from exc

    if not isinstance(info, dict):
        raise ValueError(f"No playable media found at this {platform} URL.")

    title = info.get("title") or info.get("fulltitle") or "Untitled Video"
    description = info.get("description") or ""
    views = info.get("view_count") or info.get("play_count")
    likes = info.get("like_count")
    comments = info.get("comment_count")
    creator = (
        info.get("channel")
        or info.get("uploader")
        or info.get("creator")
        or info.get("uploader_id")
        or "Unknown Creator"
    )
    creator_handle = info.get("uploader_id") or info.get("channel_id")
    follower_count = info.get("channel_follower_count") or info.get("uploader_follower_count")
    duration = info.get("duration")
    upload_date = _format_upload_date(info)
    thumbnail = info.get("thumbnail") or ""
    hashtags = extract_hashtags(title=title, description=description, raw_tags=info.get("tags"))

    if platform == "instagram" and any(
        val is None for val in (views, likes, comments, follower_count)
    ):
        ig_extra = _fetch_instagram_meta_fallback(clean_url, username=creator_handle or creator)
        views = views if views is not None else ig_extra.get("views")
        likes = likes if likes is not None else ig_extra.get("likes")
        comments = comments if comments is not None else ig_extra.get("comments")
        follower_count = (
            follower_count if follower_count is not None else ig_extra.get("follower_count")
        )
        if not thumbnail and ig_extra.get("thumbnail"):
            thumbnail = ig_extra["thumbnail"]
        if creator == "Unknown Creator" and ig_extra.get("creator_handle"):
            creator = ig_extra["creator_handle"]

    engagement_rate = compute_engagement_rate(likes=likes, comments=comments, views=views)

    missing_metrics = []
    if views is None:
        missing_metrics.append("views")
    if likes is None:
        missing_metrics.append("likes")
    if comments is None:
        missing_metrics.append("comments")
    if follower_count is None:
        missing_metrics.append("follower_count")

    normalized = {
        "url": clean_url,
        "platform": platform,
        "title": title,
        "creator": creator,
        "follower_count": int(follower_count) if follower_count is not None else None,
        "views": int(views) if views is not None else None,
        "likes": int(likes) if likes is not None else None,
        "comments": int(comments) if comments is not None else None,
        "engagement_rate": engagement_rate,
        "hashtags": hashtags,
        "duration": round(float(duration), 1) if duration is not None else None,
        "upload_date": upload_date or None,
        "thumbnail": thumbnail,
        "missing_metrics": missing_metrics,
    }

    return platform, normalized, info


def get_youtube_metadata(url: str) -> dict[str, Any]:
    """Backward-compatible wrapper returning normalized metadata for YouTube or Instagram."""
    _, normalized, _ = extract_video_info(url)
    return normalized
