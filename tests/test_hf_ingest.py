"""Offline tests of the exact streaming ingestion path with real Parquet files."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from recommenda.data import load_data
from recommenda.hf_ingest import ingest_parquet_shards, _resolve_shards, PARQUET_FALLBACK_REVISION


class HFRevisionTests(unittest.TestCase):
    def test_main_missing_review_parquet_uses_matching_older_snapshot(self):
        class API:
            def dataset_info(self, repo, revision):
                return SimpleNamespace(sha="new-main" if revision == "main" else revision)

            def list_repo_files(self, repo, repo_type, revision):
                metadata = ["raw_meta_Electronics/full-00000-of-00010.parquet"]
                if revision == "new-main":
                    return metadata + ["raw/review_categories/Electronics.jsonl"]
                if revision == PARQUET_FALLBACK_REVISION:
                    return metadata + ["raw_review_Electronics/full-00000-of-00034.parquet"]
                return []

        sha, reviews, metadata = _resolve_shards(API(), "Electronics", "main")
        self.assertEqual(sha, PARQUET_FALLBACK_REVISION)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(len(metadata), 1)
        with self.assertRaisesRegex(ValueError, "No matching"):
            _resolve_shards(API(), "Electronics", "new-main")


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Install the hf extra")
class HFIngestTests(unittest.TestCase):
    def test_full_pilot_and_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviews = ["reviews-a.parquet", "reviews-b.parquet"]
            metadata = ["metadata.parquet"]
            for name, rows in zip(reviews, [
                [{"user_id": "u1", "parent_asin": "i1", "rating": 5.,
                  "timestamp": 1700000000000, "text": "unused"}],
                [{"user_id": "u1", "parent_asin": "i2", "rating": 4.,
                  "timestamp": 1700000001000, "text": "unused"}],
            ]):
                pq.write_table(pa.Table.from_pylist(rows), root / name)
            pq.write_table(pa.Table.from_pylist([
                {"parent_asin": "i1", "title": "Headphones", "main_category": "Electronics",
                 "categories": ["Electronics", "Audio"], "price": 19.0,
                 "description": ["Great sound"], "features": ["Wireless"],
                 "images": [{"large": "https://example.com/item.jpg"}]},
                {"parent_asin": "irrelevant", "title": "Other", "main_category": "Electronics",
                 "categories": [], "price": None, "description": [], "features": [], "images": []},
            ]), root / metadata[0])
            opening = lambda name: (root / name).open("rb")
            args = dict(category="Electronics", user_fraction=1., batch_size=1)
            src = ingest_parquet_shards(opening, reviews, metadata, root / "full", **args)
            e, items, _ = load_data(root / "full")
            self.assertEqual(len(e), 2)
            self.assertEqual(e.timestamp.tolist(), [1700000000, 1700000001])
            self.assertEqual(set(items.item_id), {"i1", "i2"})
            self.assertEqual(items.loc[items.item_id == "i1", "category"].item(), "Audio")
            self.assertEqual(src["matched_metadata_items"], 1)
            self.assertEqual(src["metadata_match_rate"], .5)
            self.assertIn("whole-category", src["sampling_scope"])
            def fail(_):
                raise AssertionError("completed shard should be resumed")
            self.assertEqual(src, ingest_parquet_shards(fail, reviews, metadata, root / "full", **args))
            pilot = ingest_parquet_shards(opening, reviews, metadata, root / "pilot", review_shards=1,
                                         metadata_mode="rich", **args)
            self.assertEqual(pilot["review_rows_scanned"], 1)
            self.assertIn("partial-shard", pilot["sampling_scope"])
            self.assertEqual(pilot["review_shards_total"], 2)
            rich = ingest_parquet_shards(opening, reviews, metadata, root / "rich", metadata_mode="rich", **args)
            _, rich_items, _ = load_data(root / "rich")
            i1 = rich_items.loc[rich_items.item_id == "i1"].iloc[0]
            self.assertIn("Great sound", i1.description)
            self.assertEqual(i1.image_url, "https://example.com/item.jpg")
            self.assertEqual(rich["metadata_mode"], "rich")
