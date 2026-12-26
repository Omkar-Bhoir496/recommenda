"""Validated schemas, deterministic demo data, Amazon JSONL ingestion."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
ITEM_COLUMNS = ["item_id", "title", "category", "description", "price", "image_url"]


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_text(x) for x in value)
    if isinstance(value, dict):
        return " ".join(_text(v) for v in value.values())
    return str(value)


def normalize(events: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Never use aggregate review features from metadata; preserve event time."""
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing or not {"item_id", "title"}.issubset(items.columns):
        raise ValueError(f"Missing required columns: {missing}; items require item_id and title")
    events = events[EVENT_COLUMNS].copy()
    events = events.dropna(subset=["user_id", "item_id"])
    for col in ("user_id", "item_id"):
        events[col] = events[col].astype(str).str.strip()
    events["rating"] = pd.to_numeric(events.rating, errors="coerce")
    events["timestamp"] = pd.to_numeric(events.timestamp, errors="coerce")
    events = events.dropna().loc[lambda x: x.rating.between(1, 5) & np.isfinite(x.timestamp)
                                  & (x.timestamp >= 0) & (x.user_id != "") & (x.item_id != "")]
    # Amazon timestamps are milliseconds; canonical timestamps are Unix seconds.
    events["timestamp"] = np.where(events.timestamp > 10**11, events.timestamp / 1000,
                                   events.timestamp).astype("int64")
    events = events.sort_values(["timestamp", "user_id", "item_id", "rating"], kind="stable")
    events = events.drop_duplicates(["user_id", "item_id"], keep="first").reset_index(drop=True)
    items = items.copy().dropna(subset=["item_id"])
    items["item_id"] = items.item_id.astype(str).str.strip()
    for col in ITEM_COLUMNS:
        if col not in items:
            items[col] = None if col == "price" else ""
    for col in ("title", "category", "description", "image_url"):
        items[col] = items[col].fillna("").astype(str)
    items["price"] = pd.to_numeric(items.price, errors="coerce")
    items.loc[~np.isfinite(items.price) | (items.price < 0), "price"] = np.nan
    items = items.loc[items.item_id != "", ITEM_COLUMNS].drop_duplicates("item_id")
    # Missing metadata must not erase valid interaction data.
    missing_ids = sorted(set(events.item_id) - set(items.item_id))
    if missing_ids:
        items = pd.concat([items, pd.DataFrame([{"item_id": i, "title": f"Item {i}",
            "category": "Uncategorized", "description": "", "price": np.nan, "image_url": ""}
            for i in missing_ids])], ignore_index=True)
    items["title"] = items.title.where(items.title.str.strip() != "", items.item_id)
    items["category"] = items.category.where(items.category.str.strip() != "", "Uncategorized")
    return events, items.sort_values("item_id").reset_index(drop=True)


def save_data(directory: Path, events: pd.DataFrame, items: pd.DataFrame, source: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    events, items = normalize(events, items)
    if events.empty or items.empty:
        raise ValueError("No valid data remains.")
    events.to_csv(directory / "events.csv", index=False)
    items.to_csv(directory / "items.csv", index=False)
    (directory / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")


def load_data(directory: Path):
    events, items = normalize(pd.read_csv(directory / "events.csv", dtype={"user_id": str, "item_id": str}),
                              pd.read_csv(directory / "items.csv", dtype={"item_id": str}))
    source_path = directory / "source.json"
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else {"kind": "user_supplied"}
    return events, items, source


def demo_data(seed=42, n_users=420, per_category=45):
    """Synthetic fixture: coherent item categories, repeated preference patterns.
    NOT representative of real commerce or evidence of production model quality.
    """
    rng = np.random.default_rng(seed)
    groups = {
        "Audio": ["wireless headphones", "studio headphones", "portable speaker", "earbuds", "USB microphone"],
        "Computing": ["mechanical keyboard", "wireless mouse", "USB hub", "laptop stand", "monitor"],
        "Photography": ["camera tripod", "lens filter", "camera bag", "LED light", "memory card"],
        "Smart home": ["smart plug", "light strip", "motion sensor", "smart bulb", "temperature sensor"],
        "Gaming": ["game controller", "gaming mouse", "headset", "mouse pad", "capture card"],
        "Travel tech": ["power bank", "travel adapter", "charging cable", "car charger", "tracking tag"],
        "Office": ["webcam", "desk lamp", "document scanner", "label printer", "headset"],
        "Fitness tech": ["fitness tracker", "heart rate strap", "sports earbuds", "bike computer", "smart scale"],
    }
    brands = ["Aster", "Kite", "Nova", "Orbit", "Pioneer", "Vela"]
    features = ["compact", "premium", "portable", "ergonomic", "rechargeable", "professional"]
    catalog = []
    for g, (category, types) in enumerate(groups.items()):
        for j in range(per_category):
            product = types[j % len(types)]
            brand = brands[j % len(brands)]
            feature = features[(j // 3) % len(features)]
            catalog.append({"item_id": f"P{g:02d}{j:03d}", "title": f"{brand} {product.title()} {j+1}",
                            "category": category, "description": f"{feature} {category} {product} {brand}",
                            "price": round(float(rng.uniform(12, 280)), 2), "image_url": ""})
    rows = []
    for u in range(n_users):
        favorite = int(rng.integers(len(groups)))
        second = int((favorite + rng.integers(1, len(groups))) % len(groups))
        n = int(rng.integers(12, 26))
        start = int(rng.integers(0, 30))
        used = set()
        for t in range(n):
            g = int(rng.choice([favorite, second, int(rng.integers(len(groups)))], p=[.68, .25, .07]))
            options = [j for j in range(per_category) if (g, j) not in used]
            if not options:
                continue
            weights = 1 / (np.array(options) + 5) ** .55
            j = int(rng.choice(options, p=weights / weights.sum()))
            used.add((g, j))
            rating = int(rng.choice([2, 3, 4, 5], p=[.03, .07, .32, .58]))
            rows.append((f"U{u:04d}", f"P{g:02d}{j:03d}", rating,
                         1672531200 + (start + t * 5 + int(rng.integers(0, 5))) * 86400 + u))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS), pd.DataFrame(catalog)


def json_lines(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path.name}:{number}") from exc


def ingest_amazon(reviews: Path, metadata: Path, out: Path, user_fraction=1.0, max_events=None):
    if not 0 < user_fraction <= 1 or (max_events is not None and max_events < 1):
        raise ValueError("user_fraction must be in (0,1], max_events must be positive")
    rows = []
    for r in json_lines(reviews):
        uid, iid = r.get("user_id"), r.get("parent_asin")
        if not uid or not iid:
            continue
        # Whole-user sampling preserves histories in the full scan; a hard cap
        # stops early and is explicitly documented as potentially biased.
        fraction = int.from_bytes(hashlib.blake2b(str(uid).encode(), digest_size=8).digest(), "big") / 2**64
        if fraction >= user_fraction:
            continue
        rows.append((uid, iid, r.get("rating"), r.get("timestamp")))
        if max_events and len(rows) >= max_events:
            break
    ids = {str(row[1]) for row in rows}
    products = []
    for m in json_lines(metadata):
        iid = m.get("parent_asin")
        if str(iid) not in ids:
            continue
        images = m.get("images") or []
        image = next((im.get("large") or im.get("hi_res") or im.get("thumb") for im in images
                      if isinstance(im, dict) and (im.get("large") or im.get("hi_res") or im.get("thumb"))), "")
        categories = m.get("categories") or []
        category = _text(categories[0]) if isinstance(categories, list) and categories else _text(m.get("main_category")) or "Electronics"
        products.append({"item_id": iid, "title": _text(m.get("title")), "category": category,
                         "description": " ".join(_text(m.get(k)) for k in ("features", "description", "details", "categories")),
                         "price": m.get("price"), "image_url": image})
    save_data(out, pd.DataFrame(rows, columns=EVENT_COLUMNS), pd.DataFrame(products, columns=ITEM_COLUMNS),
              {"kind": "amazon_reviews_2023", "currency":"USD", "reviews_file": reviews.name, "metadata_file": metadata.name,
               "user_fraction": user_fraction, "max_events": max_events, "catalog_scope": "items in ingested review sample",
               "assumption": "static metadata is known; no aggregate review data used"})
