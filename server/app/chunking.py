"""Step 2 of the RAG pipeline: split a timed transcript into chunks.

Why time windows and not "every N characters"? Because every chunk must
know WHERE in the video it comes from, so the answer can jump there.
"""
import re

from . import config

NOISE = re.compile(r"\[(music|applause|laughter|silence)\]", re.IGNORECASE)


def clean(text: str) -> str:
    text = NOISE.sub(" ", text.replace("\n", " "))
    return re.sub(r"\s+", " ", text).strip()


def build_chunks(
    segments: list[dict],
    window: float = config.CHUNK_SECONDS,
    overlap: float = config.CHUNK_OVERLAP_SECONDS,
) -> list[dict]:
    """
    segments: [{"start": 12.3, "duration": 4.1, "text": "..."}] sorted by start
    returns:  [{"start": 0.0, "end": 61.2, "text": "..."}]

    A window covers [t, t + window). The next window starts at t + (window - overlap),
    so neighbouring chunks share `overlap` seconds of speech.
    """
    segments = [s for s in segments if clean(s["text"])]
    if not segments:
        return []

    step = window - overlap
    last_end = max(s["start"] + s["duration"] for s in segments)
    chunks: list[dict] = []
    t = 0.0

    while t < last_end:
        inside = [s for s in segments if s["start"] < t + window and s["start"] + s["duration"] > t]
        if inside:
            text = " ".join(clean(s["text"]) for s in inside)
            start = inside[0]["start"]
            end = max(s["start"] + s["duration"] for s in inside)
            # Skip a window that adds nothing new (long silence or one long segment).
            if not chunks or text != chunks[-1]["text"]:
                chunks.append({"start": round(start, 2), "end": round(end, 2), "text": text})
        t += step

    return chunks
