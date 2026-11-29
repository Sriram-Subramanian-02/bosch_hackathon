"""Shared ingestion and application settings. Environment overrides .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
EMBED_DOCUMENT_MODEL = os.getenv("EMBED_DOCUMENT_MODEL", "embed-v5.0-pro")
EMBED_QUERY_MODEL = os.getenv("EMBED_QUERY_MODEL", "embed-v5.0-fast")
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "2048"))
COHERE_CHAT_MODEL = os.getenv("COHERE_CHAT_MODEL", "command-a-plus-05-2026")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "owners_manual_chunks")
QDRANT_IMAGE_COLLECTION_NAME = os.getenv("QDRANT_IMAGE_COLLECTION_NAME", "owners_manual_images")
