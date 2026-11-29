import os
import settings  # Load .env before reading MongoDB configuration.

MONGO_DB_URL = os.getenv("MONGO_DB_URL", "")
if not MONGO_DB_URL:
    raise ValueError("Set MONGO_DB_URL in .env before starting the application")
