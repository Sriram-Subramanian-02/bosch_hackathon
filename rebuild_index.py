"""Rebuild manual collections, with deterministic IDs and a reusable vector cache.

Run --dry-run to inventory without API/database calls. --apply indexes all data.
Never deletes collections. Snapshots are created only after a complete run.
"""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import shutil
import urllib.request
from urllib.parse import quote
import uuid
from collections import Counter

from qdrant_client import QdrantClient, models

from model_api import Client, image_data_uri
from settings import (
    ROOT, EMBED_DOCUMENT_MODEL, EMBED_DIMENSIONS, QDRANT_URL,
    QDRANT_API_KEY, QDRANT_COLLECTION_NAME, QDRANT_IMAGE_COLLECTION_NAME,
)

MANUALS = [
    ("Hyundai Exter", "data_exter.csv", "hyundai_exter.pdf"),
    ("Hyundai Verna", "data_verna.csv", "Next_Gen_Verna.pdf"),
    ("Tata Nexon", "data_nexon.csv", "nexon-owner-manual-2022.pdf"),
    ("Tata Punch", "data_punch.csv", "punch-bsvi-09-09-21.pdf"),
]


def split_text(text, size=3500, overlap=300):
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        yield text[start:end]
        if end == len(text):
            break
        start = end - overlap


def record(payload, content, modality):
    signature = json.dumps({"payload": payload, "content": content,
                            "model": EMBED_DOCUMENT_MODEL, "dimensions": EMBED_DIMENSIONS,
                            "modality": modality}, sort_keys=True)
    ident = str(uuid.uuid5(uuid.NAMESPACE_URL, hashlib.sha256(signature.encode()).hexdigest()))
    payload["embedding_model"] = EMBED_DOCUMENT_MODEL
    payload["embedding_dimensions"] = EMBED_DIMENSIONS
    return {"id": ident, "payload": payload, "content": content}


def text_records():
    for car, csv_file, pdf in MANUALS:
        with (ROOT / "output_data" / csv_file).open(newline="") as handle:
            for row in csv.DictReader(handle):
                ids = re.findall(r"file_path=\((.*?)\)", row["image_data"])
                entries = [("Text", text, ids) for text in split_text(row["page_data"])]
                entries += [("Image", summary.strip(), [image_id]) for image_id, summary in
                            re.findall(r"<img file_path=\((.*?)\)>(.*?)</img>", row["image_data"], re.S)]
                entries += [("Table", table.strip(), ids) for table in
                            re.findall(r"<tab>(.*?)</tab>", row["tab_data"], re.S)]
                for kind, text, image_ids in entries:
                    if not text:
                        continue
                    content = f"This {kind} is extracted from the {car} owner manual. {text}"
                    payload = {"page_content": content, "metadata": {
                        "car_name": car, "page_number": int(row["page_no"]),
                        "chunk_type": kind, "image_ids": image_ids, "source_pdf": pdf,
                    }}
                    yield record(payload, content, "text")


def image_records():
    import pymupdf
    for car, csv_file, pdf in MANUALS:
        with (ROOT / "output_data" / csv_file).open(newline="") as handle:
            # Only index images referenced by summaries, which the app can resolve.
            summaries = {image_id: summary.strip() for row in csv.DictReader(handle)
                         for image_id, summary in re.findall(
                             r"<img file_path=\((.*?)\)>(.*?)</img>", row["image_data"], re.S)
                         if summary.strip()}
        with pymupdf.open(ROOT / "input_data" / pdf) as doc:
            for image_id, summary in summaries.items():
                match = re.search(r"_(\d+)_(\d+)\.[^.]+$", image_id)
                if match is None:
                    raise ValueError(f"Cannot parse image reference: {image_id}")
                page, index = map(int, match.groups())
                xref = doc[page].get_images(full=True)[index - 1][0]
                image = doc.extract_image(xref)["image"]
                uri = image_data_uri(image)
                payload = {"page_content": summary, "metadata": {
                    "image_id": image_id, "car_name": car, "page_number": page,
                    "source_pdf": pdf,
                }}
                # Same normalized image bytes are reused by user-query embeddings.
                yield record(payload, uri, "image")


def ensure_collection(client, name):
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=models.VectorParams(
            size=EMBED_DIMENSIONS, distance=models.Distance.COSINE))
    info = client.get_collection(name)
    config = info.config.params.vectors
    if isinstance(config, dict) or config.size != EMBED_DIMENSIONS or config.distance != models.Distance.COSINE:
        raise ValueError(f"{name}: incompatible vector configuration; use a new collection name")
    # Reject mixing old/unknown embeddings even when dimensions happen to match.
    if info.points_count:
        valid = client.count(name, exact=True, count_filter=models.Filter(must=[
            models.FieldCondition(key="embedding_model", match=models.MatchValue(value=EMBED_DOCUMENT_MODEL)),
            models.FieldCondition(key="embedding_dimensions", match=models.MatchValue(value=EMBED_DIMENSIONS)),
        ])).count
        if valid != client.count(name, exact=True).count:
            raise ValueError(f"{name}: existing records use a different or unknown embedding model")


def upload(client, cache, name, records, batch_size, modality, export_snapshots=False):
    ensure_collection(client, name)
    co = Client()
    if modality == "image" and records:
        # Keep even the largest possible batch below the API request-size limit.
        batch_size = min(batch_size, max(1, (18 * 1024 * 1024) // max(len(r["content"]) for r in records)))
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        existing = {str(p.id) for p in client.retrieve(name, ids=[r["id"] for r in batch],
                                                       with_payload=False, with_vectors=False)}
        pending = [r for r in batch if r["id"] not in existing]
        vectors = {}
        missing = []
        for r in pending:
            cached = cache.execute("SELECT vector FROM embeddings WHERE id=?", (r["id"],)).fetchone()
            if cached:
                vectors[r["id"]] = json.loads(cached[0])
            else:
                missing.append(r)
        if missing:
            response = co.embed(**{"texts" if modality == "text" else "images":
                                   [r["content"] for r in missing]},
                                model=EMBED_DOCUMENT_MODEL, input_type="search_document")
            for r, vector in zip(missing, response.embeddings, strict=True):
                vectors[r["id"]] = vector
                cache.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                              (r["id"], json.dumps(vector)))
            cache.commit()
        if pending:
            client.upsert(name, points=[models.PointStruct(
                id=r["id"], vector=vectors[r["id"]], payload=r["payload"]
            ) for r in pending], wait=True)
        print(f"{name}: {min(start + batch_size, len(records))}/{len(records)}; "
              f"new embeddings={len(missing)}, already indexed={len(existing)}", flush=True)
    # Verify exact expected IDs, not just a global count that could hide missing data.
    expected = {r["id"] for r in records}
    actual = set()
    offset = None
    while True:
        points, offset = client.scroll(name, limit=256, offset=offset, with_payload=False, with_vectors=False)
        actual.update(str(p.id) for p in points)
        if offset is None:
            break
    if actual != expected:
        raise ValueError(f"{name}: ID verification failed; missing={len(expected-actual)}, extra={len(actual-expected)}")
    snapshot = client.create_snapshot(name, wait=True)
    if export_snapshots:
        export_local_snapshot(name, snapshot)
    print(f"Verified {name}: {len(actual)} points; snapshot={snapshot.name}", flush=True)
    return {"points": len(actual), "snapshot": snapshot.name}


def export_local_snapshot(name, snapshot):
    # Docker's snapshot files can be owned by root. Export a user-readable copy
    # via the API so the backup can be copied without elevated permissions.
    if QDRANT_URL.startswith(("http://127.0.0.1:", "http://localhost:")):
        export = ROOT / "backups" / "exports" / snapshot.name
        export.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            f"{QDRANT_URL.rstrip('/')}/collections/{quote(name, safe='')}/snapshots/{quote(snapshot.name, safe='')}",
            headers={"api-key": QDRANT_API_KEY} if QDRANT_API_KEY else {},
        )
        temporary = export.with_suffix(".partial")
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if snapshot.checksum and hashlib.sha256(temporary.read_bytes()).hexdigest() != snapshot.checksum:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
        temporary.replace(export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--kind", choices=["text", "image", "all"], default="all")
    args = parser.parse_args()
    collections = []
    if args.kind in ("text", "all"):
        records = list(text_records())
        print("Text inventory:", dict(Counter(r["payload"]["metadata"]["chunk_type"] for r in records)), flush=True)
        collections.append((QDRANT_COLLECTION_NAME, records, 64, "text"))
    if args.kind in ("image", "all"):
        records = list(image_records())
        print("Image inventory:", dict(Counter(r["payload"]["metadata"]["car_name"] for r in records)), flush=True)
        collections.append((QDRANT_IMAGE_COLLECTION_NAME, records, 32, "image"))
    for name, records, _, _ in collections:
        if len({r["id"] for r in records}) != len(records):
            raise ValueError(f"Duplicate records in {name}")
    if args.dry_run:
        print("Dry run complete: no API or database calls.")
        return
    data_dir = ROOT / ".data"
    data_dir.mkdir(exist_ok=True)
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=120)
    # Each modality has its own report so independently resumed runs cannot
    # overwrite one another's verification and snapshot details.
    report = {"model": EMBED_DOCUMENT_MODEL, "dimensions": EMBED_DIMENSIONS, "collections": {}}
    with sqlite3.connect(data_dir / "embeddings.sqlite") as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vector TEXT NOT NULL)")
        for name, records, batch_size, modality in collections:
            report["collections"][name] = upload(client, cache, name, records, batch_size, modality, export_snapshots=True)
            (data_dir / f"index-report-{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    client.close()


if __name__ == "__main__":
    main()
