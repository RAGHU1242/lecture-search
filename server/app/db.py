"""One MongoDB client, created once and reused (important on serverless)."""
from pymongo import ASCENDING, MongoClient

from . import config

_db = None


def get_db():
    global _db
    if _db is None:
        if not config.MONGO_URI:
            raise RuntimeError("MONGO_URI is not set")
        client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=8000)
        _db = client[config.DB_NAME]
        _db.chunks.create_index([("lecture_id", ASCENDING), ("idx", ASCENDING)])
    return _db
