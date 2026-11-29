import os
import settings  # Load the repository .env before reading credentials.

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
