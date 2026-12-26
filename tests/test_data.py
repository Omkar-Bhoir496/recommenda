import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from recommenda.data import demo_data, ingest_amazon, load_data, normalize
from recommenda.split import temporal_split, targets


class DataTests(unittest.TestCase):
    def test_normalize_units_and_deduplication(self):
        rows = pd.DataFrame([("u", "i", 5, 1700000000000), ("u", "i", 4, 1700000001000),
                            ("v", "j", 0, 1700000000), ("v", "k", 4, 1700000002)],
                            columns=["user_id","item_id","rating","timestamp"])
        events, items = normalize(rows, pd.DataFrame([{"item_id": "i", "title": "Item"}]))
        self.assertEqual(list(events.timestamp), [1700000000, 1700000002])
        self.assertEqual(set(items.item_id), {"i", "k"})

    def test_split_no_timestamp_overlap(self):
        events, items = demo_data(n_users=40)
        events, _ = normalize(events, items)
        train, val, test, _ = temporal_split(events)
        self.assertLess(train.timestamp.max(), val.timestamp.min())
        self.assertLess(val.timestamp.max(), test.timestamp.min())
        self.assertEqual(len(train)+len(val)+len(test), len(events))
        self.assertFalse(set(train.index).intersection(val.index))

    def test_targets_ignore_seen_and_low_ratings(self):
        train = pd.DataFrame({"user_id": ["u"], "item_id": ["a"], "rating": [2]})
        test = pd.DataFrame({"user_id": ["u","u","u"], "item_id": ["a","b","c"], "rating": [5,3,4]})
        self.assertEqual(targets(train,test), {"u":{"c"}})

    def test_amazon_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/"reviews.jsonl").write_text(json.dumps({"user_id":"u", "parent_asin":"p", "rating":5,"timestamp":1700000000000})+"\n")
            (p/"meta.jsonl").write_text(json.dumps({"parent_asin":"p","title":"Keyboard","features":["quiet"],
                "categories":["Computing"],"average_rating":5,"rating_number":999,"price":25})+"\n")
            ingest_amazon(p/"reviews.jsonl",p/"meta.jsonl",p/"prepared")
            events, items, source = load_data(p/"prepared")
            self.assertEqual(events.iloc[0].item_id, "p")
            self.assertEqual(items.iloc[0].category,"Computing")
            self.assertNotIn("average_rating",items)
            self.assertNotIn("999",items.iloc[0].description)
            self.assertEqual(source["kind"],"amazon_reviews_2023")
