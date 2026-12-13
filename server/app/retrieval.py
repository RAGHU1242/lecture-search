"""Step 4 of the RAG pipeline: find the chunks most similar to the question.

Two ways, same result:
  * Atlas Vector Search ($vectorSearch): the database does it with an ANN index.
    Scales to millions of chunks.
  * NumPy brute force: one matrix multiply over this lecture's chunks.
    A lecture has a few hundred chunks, so this is exact and takes milliseconds.
We try Atlas first and fall back to NumPy (e.g. locally, or before the index exists).
"""
import logging

import numpy as np
from pymongo.errors import OperationFailure

log = logging.getLogger("lecture-search")

VECTOR_INDEX = "chunk_vectors"


def numpy_search(query_vec: list[float], chunks: list[dict], k: int) -> list[dict]:
    if not chunks:
        return []
    matrix = np.array([c["embedding"] for c in chunks], dtype=np.float32)  # (n_chunks, dims)
    scores = matrix @ np.array(query_vec, dtype=np.float32)  # cosine, because vectors are length 1
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def atlas_search(collection, query_vec: list[float], lecture_id: str, k: int) -> list[dict]:
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX,
                "path": "embedding",
                "queryVector": query_vec,
                "numCandidates": max(k * 20, 100),
                "limit": k,
                "filter": {"lecture_id": lecture_id},
            }
        },
        {"$project": {"embedding": 0, "score": {"$meta": "vectorSearchScore"}}},
    ]
    hits = list(collection.aggregate(pipeline))
    # Atlas reports cosine as (1 + cos) / 2 so it fits 0..1. Convert back.
    for h in hits:
        h["score"] = 2 * h["score"] - 1
    return hits


def search(collection, query_vec: list[float], lecture_id: str, k: int) -> tuple[list[dict], str]:
    try:
        hits = atlas_search(collection, query_vec, lecture_id, k)
        if hits:
            return hits, "atlas-vector-search"
    except OperationFailure:
        pass  # no vector index (local MongoDB, or index still building)
    chunks = list(collection.find({"lecture_id": lecture_id}))
    return numpy_search(query_vec, chunks, k), "numpy"


def ensure_vector_index(collection, dims: int) -> None:
    """Create the Atlas Vector Search index once. Ignored where unsupported."""
    try:
        existing = [i["name"] for i in collection.list_search_indexes()]
        if VECTOR_INDEX in existing:
            return
        from pymongo.operations import SearchIndexModel

        collection.create_search_index(
            SearchIndexModel(
                name=VECTOR_INDEX,
                type="vectorSearch",
                definition={
                    "fields": [
                        {"type": "vector", "path": "embedding", "numDimensions": dims, "similarity": "cosine"},
                        {"type": "filter", "path": "lecture_id"},
                    ]
                },
            )
        )
    except Exception as err:
        log.warning(f"vector index not created ({type(err).__name__}); using NumPy search")
