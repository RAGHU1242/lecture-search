"""All settings come from environment variables (or a local .env file)."""
import os

from dotenv import load_dotenv

load_dotenv()


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    # strip() guards against a stray space/newline pasted into a dashboard
    return value.strip() if isinstance(value, str) else value


# MONGODB_URI is the name Vercel's MongoDB Atlas integration uses.
MONGO_URI = env("MONGO_URI") or env("MONGODB_URI")
DB_NAME = "lecture-search"

# "gemini" for real use. "fake" runs offline with simple word-matching
# embeddings: only for tests and trying the app without an API key.
LLM_PROVIDER = env("LLM_PROVIDER", "gemini")
GEMINI_API_KEY = env("GEMINI_API_KEY")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = env("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768

# Chunking: 60-second windows that overlap by 15 seconds, so a sentence
# cut at a window edge still appears whole in the next window.
CHUNK_SECONDS = 60
CHUNK_OVERLAP_SECONDS = 15
TOP_K = 5

MAX_VIDEO_MINUTES = int(env("MAX_VIDEO_MINUTES", "90"))

# Frontend URLs allowed to call the API (comma separated).
CLIENT_URLS = [u.strip() for u in (env("CLIENT_URL", "http://localhost:5173") or "").split(",") if u.strip()]
