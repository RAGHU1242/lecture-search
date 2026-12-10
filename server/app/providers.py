"""The AI models behind the app, behind one small interface.

GeminiProvider: real embeddings + answers (Google Gemini API).
FakeProvider:   offline stand-in for tests (no API key, no internet).

Keeping both behind the same methods means the rest of the code never
cares which one is running; swapping in OpenAI or a HuggingFace model
would only touch this file.
"""
import hashlib
import json
import math
import re

import numpy as np

from . import config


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

    def transcribe_youtube(self, url: str) -> list[dict]:
        """Fallback when YouTube captions can't be fetched: Gemini watches the video."""
        from google.genai import types

        prompt = (
            "Transcribe the speech in this video. Return a JSON array of objects "
            '{"start": <seconds from the beginning, number>, "text": <what was said>}, '
            "one object roughly every 10-20 seconds, in order. Speech only, no descriptions."
        )
        res = self.client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=types.Content(parts=[types.Part.from_uri(file_uri=url), types.Part(text=prompt)]),
            config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
        )
        items = json.loads(res.text)
        items = sorted((i for i in items if str(i.get("text", "")).strip()), key=lambda i: float(i["start"]))
        segments = []
        for n, item in enumerate(items):
            start = float(item["start"])
            nxt = float(items[n + 1]["start"]) if n + 1 < len(items) else start + 10
            segments.append({"start": start, "duration": max(nxt - start, 1.0), "text": str(item["text"])})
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

    def transcribe_youtube(self, url: str) -> list[dict]:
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
