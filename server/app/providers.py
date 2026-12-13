"""The AI models behind the app, behind one small interface.

GeminiProvider: real embeddings + answers (Google Gemini API).
FakeProvider:   offline stand-in for tests (no API key, no internet).

Keeping both behind the same methods means the rest of the code never
cares which one is running; swapping in OpenAI or a HuggingFace model
would only touch this file.
"""
import hashlib
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config

log = logging.getLogger("lecture-search")


def normalize(vec) -> list[float]:
    """Scale a vector to length 1, so a dot product equals cosine similarity."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).tolist() if norm else arr.tolist()


class GeminiProvider:
    # Cosine similarity below this means "nothing in the lecture is about it".
    min_score = 0.45

    def __init__(self):
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai  # imported here so tests don't need it

        self.genai = genai
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for i in range(0, len(texts), 100):  # the API takes up to 100 texts per call
            res = self.client.models.embed_content(
                model=config.EMBED_MODEL,
                contents=texts[i : i + 100],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM),
            )
            vectors.extend(normalize(e.values) for e in res.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def generate(self, prompt: str) -> str:
        from google.genai import types

        res = self.client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return (res.text or "").strip()

    def transcribe_youtube(self, url: str, duration: float | None) -> list[dict]:
        """Fallback when YouTube captions can't be fetched: Gemini listens to the video.

        The model writes the words correctly but guesses the times. So we cut the video
        into clips whose start and end we choose ourselves, and place the words inside them."""
        if not duration:
            raise RuntimeError("video length unknown")
        from google.genai import types

        began = time.monotonic()
        timings: list[str] = []

        def transcribe_clip(clip: tuple[int, int]) -> list[dict]:
            start, end = clip
            video = types.Part(
                file_data=types.FileData(file_uri=url),
                # We only need the speech, so 1 frame every 10 seconds is enough.
                video_metadata=types.VideoMetadata(fps=0.1, start_offset=f"{start}s", end_offset=f"{end}s"),
            )
            problems = []
            for attempt in range(4):
                try:
                    res = self.client.models.generate_content(
                        model=config.GEMINI_MODEL,
                        contents=types.Content(parts=[video, types.Part(text=TRANSCRIBE_PROMPT)]),
                        config=types.GenerateContentConfig(
                            # A retry at temperature 0 would fail the same way, so vary it.
                            temperature=0.3 * attempt,
                            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
                        ),
                    )
                    if not res.text:
                        why = res.candidates[0].finish_reason if res.candidates else res.prompt_feedback
                        raise RuntimeError(f"empty reply ({why})")
                    result = spread_over_clip(res.text, start, end)
                    timings.append(f"{start}s: {time.monotonic() - began:.0f}s {problems or ''}")
                    return result
                except Exception as err:
                    problems.append(f"{time.monotonic() - began:.0f}s {str(err)[:160]}")
                    if "429" in str(err):  # the per-minute limit of the free tier
                        time.sleep(10)
            raise RuntimeError(f"clip {start}-{end}s failed: {problems}")

        # One request per clip, all together. map() keeps the clips in order.
        with ThreadPoolExecutor(max_workers=12) as pool:
            parts = list(pool.map(transcribe_clip, clip_ranges(duration)))
        log.warning(f"transcribed {len(parts)} clips; finished at: {'; '.join(timings)}")
        return [segment for part in parts for segment in part]


CLIP_SECONDS = 240

TRANSCRIBE_PROMPT = """Transcribe all the speech in this video clip, in the original language, word for word.
Write each sentence on its own line. Write no times, headings, notes or descriptions.
If nobody speaks, reply with exactly: NO_SPEECH"""


def clip_ranges(duration: float) -> list[tuple[int, int]]:
    """Cut a video into equal clips of about CLIP_SECONDS."""
    total = math.ceil(duration)
    count = max(1, math.ceil(total / CLIP_SECONDS))
    edges = [round(total * i / count) for i in range(count + 1)]
    return list(zip(edges, edges[1:]))


def spread_over_clip(text: str, start: int, end: int) -> list[dict]:
    """Give every sentence a time: the clip's start, plus its share of the clip by word count.
    People speak at a fairly steady speed, and an error can't grow past one clip."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]
    if not sentences or "NO_SPEECH" in text:
        return []
    words = sum(len(s.split()) for s in sentences)
    if words > 6 * (end - start):  # nobody speaks 6 words a second: this isn't just this clip
        raise RuntimeError(f"{words} words for a clip of {end - start}s")

    segments = []
    at = float(start)
    for sentence in sentences:
        length = (end - start) * len(sentence.split()) / words
        segments.append({"start": round(at, 2), "duration": round(length, 2), "text": sentence})
        at += length
    return segments


class FakeProvider:
    """Offline stand-in: 'embeddings' are hashed word counts, answers are extracts.
    Good enough to test the plumbing; NOT semantic search."""

    min_score = 0.1
    dims = 256
    stop = set("the a an is are was were of to in on for and or it this that what how why does do did with as be by at from".split())

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in self.stop:
                continue
            word = word[:-1] if word.endswith("s") and len(word) > 3 else word  # crude plural handling
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
        return normalize(vec) if any(vec) else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def generate(self, prompt: str) -> str:
        first = re.search(r"^\[S1\] \([^\n]*\n(.+)", prompt, re.MULTILINE)  # the first excerpt, not the rules
        extract = first.group(1).strip() if first else ""
        return f"(offline test mode) The lecture covers this here: {extract[:300]} [S1]"

    def transcribe_youtube(self, url: str, duration: float | None) -> list[dict]:
        raise RuntimeError("Captions unavailable and transcription needs a GEMINI_API_KEY")


_provider = None


def get_provider():
    global _provider
    if _provider is None:
        _provider = FakeProvider() if config.LLM_PROVIDER == "fake" else GeminiProvider()
    return _provider


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
