"""Copy verified local snapshots to an empty cloud destination, without embedding.

Use --verify-only for subsequent comparisons. Existing cloud collections are
never overwritten. Credentials are read from the repository's ignored .env.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parent
COLLECTIONS = ("owners_manual_chunks", "owners_manual_images")


def load_verified_snapshot(source, name):
    report = json.loads((ROOT / '.data' / f'index-report-{name}.json').read_text())
    entry = report['collections'][name]
    snapshot_name = entry['snapshot']
    if Path(snapshot_name).name != snapshot_name:
        raise ValueError(f'{name}: invalid snapshot filename')
    file = ROOT / 'backups' / 'exports' / snapshot_name
    snapshot = next((s for s in source.list_snapshots(name) if s.name == snapshot_name), None)
    if snapshot is None or not snapshot.checksum:
        raise ValueError(f'{name}: no checksum available from local Qdrant; rebuild a fresh snapshot')
    checksum = hashlib.sha256(file.read_bytes()).hexdigest()
    if checksum != snapshot.checksum:
        raise ValueError(f'{name}: snapshot checksum mismatch')
    if source.count(name, exact=True).count != entry['points']:
        raise ValueError(f'{name}: local count changed; create and verify a fresh snapshot')
    return file, checksum


def verify_collection(source, target, name):
    count = source.count(name, exact=True).count
    if target.count(name, exact=True).count != count:
        raise ValueError(f"{name}: source and target counts differ")
    if source.get_collection(name).config.params.vectors != target.get_collection(name).config.params.vectors:
        raise ValueError(f"{name}: vector configurations differ")
    offset, verified = None, 0
    digest = hashlib.sha256()
    samples = []
    while True:
        points, offset = source.scroll(name, offset=offset, limit=128,
                                       with_payload=True, with_vectors=True)
        copies = {str(p.id): p for p in target.retrieve(
            name, ids=[p.id for p in points], with_payload=True, with_vectors=True,
        )} if points else {}
        for point in points:
            copied = copies.get(str(point.id))
            if copied is None or point.payload != copied.payload or point.vector != copied.vector:
                raise ValueError(f"{name}: data mismatch for point {point.id}")
            digest.update(json.dumps([str(point.id), point.payload, point.vector],
                                     sort_keys=True, separators=(",", ":")).encode())
            digest.update(b"\n")
            if len(samples) < 3:
                samples.append(point.vector)
        verified += len(points)
        if offset is None:
            break
    assert verified == count
    for vector in samples:
        # Exact search avoids differences caused only by approximate index layout.
        kwargs = dict(collection_name=name, query=vector, limit=5,
                      search_params=models.SearchParams(exact=True), with_payload=False)
        local_hits = source.query_points(**kwargs).points
        cloud_hits = target.query_points(**kwargs).points
        if [round(p.score, 6) for p in local_hits] != [round(p.score, 6) for p in cloud_hits]:
            raise ValueError(f"{name}: search scores differ")
    print(f"Verified {name}: {verified} identical IDs, payloads and vectors; search scores match", flush=True)
    return {"points": verified, "sha256": digest.hexdigest(), "search_checks": len(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    cloud_url = os.environ["QDRANT_CLOUD_URL"].rstrip("/")
    key = os.environ["QDRANT_CLOUD_API_KEY"]
    if not cloud_url.startswith("https://"):
        raise ValueError("The cloud endpoint must use HTTPS")
    source = QdrantClient(url="http://127.0.0.1:6333", timeout=180)
    target = QdrantClient(url=cloud_url, port=443, api_key=key, timeout=180)
    report = {"destination": cloud_url, "collections": {},
              "verified_at": datetime.now(timezone.utc).isoformat()}
    try:
        if args.apply:
            existing = {c.name for c in target.get_collections().collections}
            if existing.intersection(COLLECTIONS):
                raise ValueError("Destination collections already exist; use --verify-only. No overwrite performed.")
            # Validate both backups before the first cloud write.
            snapshots = {name: load_verified_snapshot(source, name) for name in COLLECTIONS}
            with httpx.Client(headers={"api-key": key}, timeout=300) as http:
                for name, (file, checksum) in snapshots.items():
                    print(f"Uploading {name}: {file.stat().st_size / 1024**2:.1f} MiB", flush=True)
                    # Recheck immediately before snapshot recovery, which would
                    # otherwise overwrite an existing collection.
                    if target.collection_exists(name):
                        raise ValueError(f"{name}: collection appeared during migration; refusing overwrite")
                    with file.open("rb") as handle:
                        response = http.post(
                            f"{cloud_url}/collections/{name}/snapshots/upload",
                            params={"wait": "true", "priority": "snapshot", "checksum": checksum},
                            files={"snapshot": (file.name, handle, "application/octet-stream")},
                        )
                    if response.status_code != 200 or response.json().get("result") is not True:
                        raise RuntimeError(f"{name}: upload HTTP {response.status_code}: "
                                           + response.text.replace(key, "[REDACTED]")[:500])
                    print(f"Restored {name} on cloud", flush=True)
            # Cloud strict mode requires indexes for the image-context filters.
            for field in ("metadata.chunk_type", "metadata.image_ids"):
                target.create_payload_index(
                    "owners_manual_chunks", field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
                )
        for name in COLLECTIONS:
            report["collections"][name] = verify_collection(source, target, name)
        (ROOT / '.data').mkdir(exist_ok=True)
        (ROOT / ".data" / "cloud-migration-report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    main()
