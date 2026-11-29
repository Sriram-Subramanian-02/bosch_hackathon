"""Export indexed manual images, then restore them idempotently to MongoDB.

Use .venv-ingest/bin/python restore_manual_images.py --export, followed by
.venv/bin/python restore_manual_images.py --apply. No model API calls are made.
"""
import argparse
import base64
import hashlib
import json
import os

from settings import ROOT

EXPORT = ROOT / '.data' / 'manual-images.jsonl'


def export_images():
    from rebuild_index import image_records

    EXPORT.parent.mkdir(exist_ok=True)
    count = 0
    temporary = EXPORT.with_suffix('.tmp')
    with temporary.open('w') as handle:
        for record in image_records():
            encoded = record['content'].split(',', 1)[1]
            item = {
                'file_name': record['payload']['metadata']['image_id'],
                'encoded_val': encoded,
                'sha256': hashlib.sha256(base64.b64decode(encoded)).hexdigest(),
            }
            handle.write(json.dumps(item) + '\n')
            count += 1
    temporary.replace(EXPORT)
    print(f'Exported {count} images', flush=True)


def restore_images():
    from pymongo import MongoClient, UpdateOne

    uri = os.environ.get('MONGO_DB_URL')
    if not uri:
        raise ValueError('Set MONGO_DB_URL in .env first')
    expected = {}
    with EXPORT.open() as handle:
        for line in handle:
            item = json.loads(line)
            if item['file_name'] in expected:
                raise ValueError('Duplicate filename in export')
            if hashlib.sha256(base64.b64decode(item['encoded_val'], validate=True)).hexdigest() != item['sha256']:
                raise ValueError('Invalid image checksum in export')
            expected[item['file_name']] = item
    if not expected:
        raise ValueError('Empty image export')
    with MongoClient(uri, serverSelectionTimeoutMS=15000) as client:
        collection = client.bosch.images_v1
        collection.create_index('file_name', unique=True)
        items = list(expected.values())
        for start in range(0, len(items), 100):
            collection.bulk_write([
                UpdateOne({'file_name': item['file_name']}, {'$set': item}, upsert=True)
                for item in items[start:start + 100]
            ], ordered=False)
            print(f'Restored {min(start + 100, len(items))}/{len(items)}', flush=True)
        verified = set()
        for item in collection.find({'file_name': {'$in': list(expected)}}, {'_id': 0}):
            digest = hashlib.sha256(base64.b64decode(item['encoded_val'], validate=True)).hexdigest()
            if digest != expected[item['file_name']]['sha256']:
                raise ValueError(f"Stored image mismatch: {item['file_name']}")
            verified.add(item['file_name'])
        if verified != set(expected):
            raise ValueError('Stored image inventory mismatch')
        report = {'database': 'bosch', 'collection': 'images_v1', 'verified_images': len(verified)}
        (ROOT / '.data' / 'mongo-image-restore-report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'Verified all {len(verified)} stored images', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export', action='store_true')
    mode.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    export_images() if args.export else restore_images()
