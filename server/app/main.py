"""Lecture Search API (FastAPI).

POST /api/lectures                 add a YouTube lecture (transcribe -> chunk -> embed -> store)
GET  /api/lectures                 list lectures
GET  /api/lectures/{id}            one lecture + its transcript
POST /api/lectures/{id}/ask        ask a question -> answer + timestamped sources
DELETE /api/lectures/{id}          remove a lecture

Routes are plain `def` (not `async def`): the work is blocking network calls,
and FastAPI runs plain functions in a thread pool so the server stays responsive.
"""
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config
from .chunking import build_chunks
from .db import get_db
from .providers import get_provider
from .rag import answer_question
from .retrieval import ensure_vector_index, search
from .transcript import extract_video_id, fetch_metadata, get_transcript

log = logging.getLogger("lecture-search")
logging.disable(logging.INFO)  # keep only warnings and errors in the log

app = FastAPI(title="Lecture Search API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CLIENT_URLS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class AddLecture(BaseModel):
    url: str = Field(..., min_length=5, max_length=300)
    duration: float | None = Field(None, gt=0)  # length in seconds, from the YouTube player


class Ask(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


def public_lecture(doc: dict, with_transcript: bool = False) -> dict:
    out = {
        "id": doc["_id"],
        "title": doc["title"],
        "channel": doc.get("channel", ""),
        "duration": doc.get("duration", 0),
        "chunkCount": doc.get("chunk_count", 0),
        "transcriptSource": doc.get("transcript_source"),
        "createdAt": doc.get("created_at"),
    }
    if with_transcript:
        out["segments"] = doc.get("segments", [])
    return out


@app.get("/api/health")
def health():
    return {"ok": True, "provider": config.LLM_PROVIDER}


@app.get("/api/lectures")
def list_lectures():
    docs = get_db().lectures.find({}, {"segments": 0}).sort("created_at", -1).limit(50)
    return {"lectures": [public_lecture(d) for d in docs]}


@app.post("/api/lectures", status_code=201)
def add_lecture(body: AddLecture):
    video_id = extract_video_id(body.url)
    if not video_id:
        raise HTTPException(400, "That doesn't look like a YouTube link")

    db = get_db()
    existing = db.lectures.find_one({"_id": video_id}, {"segments": 0})
    if existing:  # already indexed: reuse it instead of paying for embeddings again
        return {"lecture": public_lecture(existing), "cached": True}

    try:
        meta = fetch_metadata(video_id)
    except ValueError as err:
        raise HTTPException(404, str(err))

    too_long = HTTPException(400, f"Please use a lecture shorter than {config.MAX_VIDEO_MINUTES} minutes")
    if body.duration and body.duration > config.MAX_VIDEO_MINUTES * 60:
        raise too_long

    provider = get_provider()

    # 1. Transcript with timestamps
    try:
        segments, source = get_transcript(video_id, provider, body.duration)
    except Exception as err:
        log.warning(f"transcript failed for {video_id}: {err}")
        raise HTTPException(422, "Couldn't get a transcript for this video. Try a lecture that has captions.")
    if not segments:
        raise HTTPException(422, "This video has no speech to search")

    duration = max(s["start"] + s["duration"] for s in segments)
    if duration > config.MAX_VIDEO_MINUTES * 60:
        raise too_long

    # 2. Chunks  3. Embeddings
    chunks = build_chunks(segments)
    try:
        vectors = provider.embed_documents([c["text"] for c in chunks])
    except Exception as err:
        log.warning(f"embedding failed: {err}")
        raise HTTPException(502, "The AI service is busy. Please try again in a minute.")

    # Store chunks first, then the lecture, so a lecture never exists without its chunks.
    db.chunks.delete_many({"lecture_id": video_id})
    db.chunks.insert_many(
        [{"lecture_id": video_id, "idx": i, **c, "embedding": v} for i, (c, v) in enumerate(zip(chunks, vectors))]
    )
    doc = {
        "_id": video_id,
        "title": meta["title"],
        "channel": meta["channel"],
        "duration": round(duration),
        "segments": [{"start": round(s["start"], 2), "text": s["text"]} for s in segments],
        "chunk_count": len(chunks),
        "transcript_source": source,
        "created_at": datetime.now(timezone.utc),
    }
    db.lectures.insert_one(doc)
    ensure_vector_index(db.chunks, len(vectors[0]))

    return {"lecture": public_lecture(doc), "cached": False}


@app.get("/api/lectures/{lecture_id}")
def get_lecture(lecture_id: str):
    doc = get_db().lectures.find_one({"_id": lecture_id})
    if not doc:
        raise HTTPException(404, "Lecture not found")
    return {"lecture": public_lecture(doc, with_transcript=True)}


@app.post("/api/lectures/{lecture_id}/ask")
def ask(lecture_id: str, body: Ask):
    db = get_db()
    lecture = db.lectures.find_one({"_id": lecture_id}, {"title": 1})
    if not lecture:
        raise HTTPException(404, "Lecture not found")

    provider = get_provider()
    try:
        query_vec = provider.embed_query(body.question)                       # 4a. embed the question
        hits, method = search(db.chunks, query_vec, lecture_id, config.TOP_K)  # 4b. nearest chunks
        result = answer_question(provider, lecture["title"], body.question, hits)  # 5. grounded answer
    except Exception as err:
        log.warning(f"ask failed: {err}")
        raise HTTPException(502, "The AI service is busy. Please try again in a minute.")

    return {**result, "searchMethod": method}


@app.delete("/api/lectures/{lecture_id}")
def delete_lecture(lecture_id: str):
    db = get_db()
    if not db.lectures.find_one_and_delete({"_id": lecture_id}):
        raise HTTPException(404, "Lecture not found")
    db.chunks.delete_many({"lecture_id": lecture_id})
    return {"message": "Lecture deleted"}
