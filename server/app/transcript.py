"""Step 1 of the RAG pipeline: get the lecture's words WITH timestamps."""
import re

import httpx
from youtube_transcript_api import YouTubeTranscriptApi

VIDEO_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def extract_video_id(url_or_id: str) -> str | None:
    text = (url_or_id or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):
        return text
    match = VIDEO_ID.search(text)
    return match.group(1) if match else None


def fetch_metadata(video_id: str) -> dict:
    """Title and channel from YouTube's public oEmbed endpoint (no API key needed)."""
    try:
        res = httpx.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        if res.status_code == 200:
            data = res.json()
            return {"title": data.get("title", "Untitled lecture"), "channel": data.get("author_name", "")}
        if res.status_code in (400, 404):
            raise ValueError("Video not found or not public")
    except httpx.HTTPError:
        pass
    return {"title": "Untitled lecture", "channel": ""}


def fetch_captions(video_id: str) -> list[dict]:
    """Ready-made YouTube captions (fast, exact timestamps). Can fail when a video
    has no captions, or when YouTube blocks requests from cloud servers."""
    fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en", "en-IN", "en-US", "en-GB", "hi", "te"])
    return [{"start": float(s.start), "duration": float(s.duration), "text": s.text} for s in fetched]


def get_transcript(video_id: str, provider, duration: float | None = None) -> tuple[list[dict], str]:
    """Try captions first; if that fails, let the AI model transcribe the video."""
    try:
        segments = fetch_captions(video_id)
        if segments:
            return segments, "youtube-captions"
        reason = "empty"
    except Exception as err:  # no captions, blocked IP, etc.
        reason = type(err).__name__

    try:
        return provider.transcribe_youtube(f"https://www.youtube.com/watch?v={video_id}", duration), "ai-transcription"
    except Exception as err:
        raise RuntimeError(f"captions: {reason}; AI transcription: {type(err).__name__}: {err}") from err
