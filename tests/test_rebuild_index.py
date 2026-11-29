import sqlite3
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client import QdrantClient, models

import rebuild_index as ingestion
from settings import EMBED_DIMENSIONS


class RebuildTests(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.cache = sqlite3.connect(":memory:")
        self.cache.execute("CREATE TABLE embeddings (id TEXT PRIMARY KEY, vector TEXT NOT NULL)")
        self.records = [ingestion.record(
            {"page_content": "Example manual", "metadata": {"car_name": "Hyundai Exter"}},
            "Example manual", "text",
        )]

    def tearDown(self):
        self.client.close()
        self.cache.close()

    def run_upload(self):
        with patch.object(self.client, "create_snapshot", return_value=SimpleNamespace(name="test.snapshot")):
            with redirect_stdout(StringIO()):
                return ingestion.upload(self.client, self.cache, "test", self.records, 32, "text")

    def test_resume_and_rebuild_reuse_vectors_without_api_calls(self):
        vectors = [[1.0] + [0.0] * (EMBED_DIMENSIONS - 1)]
        with patch.object(ingestion.Client, "embed", return_value=SimpleNamespace(embeddings=vectors)) as embed:
            self.assertEqual(self.run_upload()["points"], 1)
            embed.assert_called_once()
        with patch.object(ingestion.Client, "embed", side_effect=AssertionError("Unexpected paid API call")):
            self.assertEqual(self.run_upload()["points"], 1)
            self.client.delete_collection("test")
            self.assertEqual(self.run_upload()["points"], 1)

    def test_rejects_wrong_dimensions(self):
        self.client.create_collection("test", vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE))
        with self.assertRaisesRegex(ValueError, "incompatible vector"):
            ingestion.ensure_collection(self.client, "test")

    def test_rejects_unknown_model_even_with_matching_dimensions(self):
        self.client.create_collection("test", vectors_config=models.VectorParams(size=EMBED_DIMENSIONS, distance=models.Distance.COSINE))
        self.client.upsert("test", points=[models.PointStruct(id=1, vector=[1.0] * EMBED_DIMENSIONS, payload={})])
        with self.assertRaisesRegex(ValueError, "different or unknown"):
            ingestion.ensure_collection(self.client, "test")

    def test_all_manuals_have_required_metadata(self):
        records = list(ingestion.text_records())
        self.assertEqual({r["payload"]["metadata"]["car_name"] for r in records},
                         {manual[0] for manual in ingestion.MANUALS})
        self.assertEqual(len({r["id"] for r in records}), len(records))
        for r in records:
            metadata = r["payload"]["metadata"]
            self.assertGreaterEqual(metadata["page_number"], 0)
            self.assertIsInstance(metadata["image_ids"], list)
            if metadata["chunk_type"] == "Image":
                self.assertEqual(len(metadata["image_ids"]), 1)


if __name__ == "__main__":
    unittest.main()
