"""Cohere v2 calls shared by indexing and the application.

Small compatibility wrapper keeps existing response.embeddings / response.text
callers working without depending on the legacy Cohere SDK's response shapes.
"""
import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

from settings import (
    COHERE_API_KEY, COHERE_CHAT_MODEL, EMBED_DIMENSIONS,
    EMBED_DOCUMENT_MODEL, EMBED_QUERY_MODEL, ROOT,
)


def _pace_requests():
    """Share a conservative trial-key rate limit across indexing processes."""
    import portalocker
    interval = float(os.getenv("COHERE_REQUEST_INTERVAL", "1.7"))
    if interval <= 0:
        return
    directory = ROOT / ".data"
    directory.mkdir(exist_ok=True)
    with portalocker.Lock(str(directory / "cohere-request.lock"), mode="a+", timeout=180) as lock:
        lock.seek(0)
        previous = float(lock.read() or "0")
        time.sleep(max(0, interval - (time.time() - previous)))
        lock.seek(0)
        lock.truncate()
        lock.write(str(time.time()))
        lock.flush()


def request(path, payload, api_key=None):
    key = api_key or COHERE_API_KEY
    if not key:
        raise ValueError("Set COHERE_API_KEY in .env before calling Cohere")
    for attempt in range(6):
        _pace_requests()
        req = urllib.request.Request(
            "https://api.cohere.com/v2/" + path,
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            message = exc.read().decode(errors="replace").replace(key, "[REDACTED]")
            if exc.code == 429 and 'api calls / month' in message.lower():
                raise RuntimeError(
                    'Cohere monthly API quota exhausted. Update COHERE_API_KEY '
                    'with a key that has available quota, or wait for the quota to reset.'
                ) from None
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"Cohere {path} HTTP {exc.code}: {message[:600]}") from None
            retry_after = exc.headers.get("Retry-After", "")
            delay = float(retry_after) if retry_after.isdigit() else min(60, 2 ** (attempt + 2))
            print(f"Cohere HTTP {exc.code}; retrying in {delay:g}s: {message[:180]}", flush=True)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise RuntimeError("Cohere request failed after network retries") from None
            time.sleep(2 ** attempt)


class Client:
    def __init__(self, api_key=None):
        self.api_key = api_key or COHERE_API_KEY

    def embed(self, *, texts=None, images=None, model=None, input_type="search_query"):
        items = texts if texts is not None else images
        if not items:
            return SimpleNamespace(embeddings=[])
        model = model or (EMBED_QUERY_MODEL if input_type == "search_query" else EMBED_DOCUMENT_MODEL)
        payload = {
            "model": model, "input_type": input_type,
            "embedding_types": ["float"], "output_dimension": EMBED_DIMENSIONS,
            "texts" if texts is not None else "images": items,
        }
        result = request("embed", payload, self.api_key)
        vectors = result["embeddings"]["float"]
        if len(vectors) != len(items) or any(
            len(v) != EMBED_DIMENSIONS or not all(math.isfinite(x) for x in v)
            for v in vectors
        ):
            raise ValueError("Cohere returned an unexpected embedding shape or non-finite values")
        return SimpleNamespace(embeddings=vectors, meta=result.get("meta", {}))

    def chat(self, *, message, model=None, temperature=0):
        model = model or COHERE_CHAT_MODEL
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": message}],
            "temperature": temperature,
        }
        if model.startswith(("command-a-plus", "command-a-reasoning")):
            # Keep reasoning in its own response block. With Command A+, the
            # disabled mode can merge it into text and break filename/JSON output.
            payload["thinking"] = {"type": "enabled"}
        result = request("chat", payload, self.api_key)
        return SimpleNamespace(text="".join(
            item.get("text", "") for item in result["message"]["content"]
            if item.get("type") == "text"
        ))


def image_data_uri(content):
    """Normalize PDF images and user uploads to a bounded PNG for the API."""
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(content)) as source:
        image = source.convert("RGB")
        image.thumbnail((1024, 1024))
        output = BytesIO()
        image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()
