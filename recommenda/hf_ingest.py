"""Column-projected, resumable ingestion of the official Amazon 2023 Parquet data.

Hugging Face files are opened using a seekable remote filesystem. PyArrow reads
only the required Parquet columns in batches. This is still a network scan of
the chosen shards, not an assertion of zero transfer.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd

from .data import EVENT_COLUMNS, ITEM_COLUMNS, _text, save_data

REPO = "McAuley-Lab/Amazon-Reviews-2023"
# Official snapshot containing both Electronics review and metadata Parquet files.
PARQUET_FALLBACK_REVISION = "758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a"
REVIEW_FIELDS = ["user_id", "parent_asin", "rating", "timestamp"]
LEAN_FIELDS = ["parent_asin", "title", "main_category", "categories", "price"]
RICH_FIELDS = LEAN_FIELDS + ["description", "features", "images"]
CACHE_FORMAT = 1


def _fraction(uid: str) -> float:
    """Same deterministic user sampling scheme as JSONL ingestion."""
    return int.from_bytes(hashlib.blake2b(uid.encode(), digest_size=8).digest(), "big") / 2**64


def _stamp(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return int(value.timestamp())
    return value


def _finite(value):
    if isinstance(value, (float, int)) and not np.isfinite(value):
        return None
    return value


def _first_image(value):
    # Parquet encodings may present images as a list of structs or struct-of-lists.
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return ""
    for image in value:
        if isinstance(image, dict):
            for field in ("large", "hi_res", "thumb"):
                urls = image.get(field, "")
                if not isinstance(urls, list):
                    urls = [urls]
                for url in urls:
                    if isinstance(url, str) and url.startswith("https://"):
                        return url
    return ""


def _metadata_row(row, fallback_category, mode):
    cats = row.get("categories")
    if isinstance(cats, list):
        values = [_text(x).strip() for x in cats if x is not None]
        category = next((x for x in reversed(values) if x), "")
    else:
        category = _text(cats).strip()
    if not category:
        category = _text(row.get("main_category")).strip() or fallback_category.replace("_", " ")
    description = ""
    if mode == "rich":
        description = " ".join(_text(row.get(key)) for key in ("features", "description"))[:4000]
    price = row.get("price")
    try:
        price = float(price) if price is not None else None
        if price is not None and not np.isfinite(price):
            price = None
    except (TypeError, ValueError):
        price = None
    return {"item_id": str(row["parent_asin"]), "title": _text(row.get("title"))[:500],
            "category": category[:300], "description": description, "price": price,
            "image_url": _first_image(row.get("images")) if mode == "rich" else ""}


def _review_shard(open_file, path, user_fraction, batch_size):
    import pyarrow.parquet as pq
    import pyarrow as pa

    events, scanned = [], 0
    with open_file(path) as remote:
        parquet = pq.ParquetFile(remote)
        missing = set(REVIEW_FIELDS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{path}: missing expected review columns {sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=batch_size, columns=REVIEW_FIELDS, use_threads=False):
            scanned += batch.num_rows
            uids = batch.column(batch.schema.get_field_index("user_id")).to_pylist()
            selected = [i for i, uid in enumerate(uids) if uid is not None and _fraction(str(uid)) < user_fraction]
            if not selected:
                continue
            for row in batch.take(pa.array(selected, type=pa.int32())).to_pylist():
                if row.get("parent_asin") and row.get("user_id"):
                    events.append([str(row["user_id"]), str(row["parent_asin"]), _finite(row.get("rating")), _finite(_stamp(row.get("timestamp")))])
    return {"rows_scanned": scanned, "records": events}


def _metadata_shard(open_file, path, ids, category, mode, batch_size):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    records, scanned = [], 0
    values = pa.array(sorted(ids), type=pa.string())
    with open_file(path) as remote:
        parquet = pq.ParquetFile(remote)
        fields = set(parquet.schema_arrow.names)
        if "parent_asin" not in fields:
            raise ValueError(f"{path}: missing metadata parent_asin")
        cols = [x for x in (LEAN_FIELDS if mode == "lean" else RICH_FIELDS) if x in fields]
        for batch in parquet.iter_batches(batch_size=batch_size, columns=cols, use_threads=False):
            scanned += batch.num_rows
            keys = pc.cast(batch.column(batch.schema.get_field_index("parent_asin")),pa.string())
            selected = batch.filter(pc.is_in(keys, value_set=values))
            for row in selected.to_pylist():
                if row.get("parent_asin"):
                    records.append(_metadata_row(row, category, mode))
    return {"rows_scanned": scanned, "records": records}


def _shard_checkpoint(path: Path, reader: Callable[[], dict], retries=3):
    """Resume completed shards, never cache a partially completed shard."""
    if path.is_file():
        # A corrupted checkpoint may indicate a previous interrupted write or disk issue.
        # Do not silently accept it.
        try:
            data=json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data.get("records"), list) or not isinstance(data.get("rows_scanned"), int):
                raise ValueError("invalid checkpoint")
            return data, True
        except (ValueError, OSError) as exc:
            print(f"Invalid checkpoint {path.name}; rereading shard ({exc})", flush=True)
    for attempt in range(1,retries+1):
        try:
            data = reader()
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False),encoding="utf-8")
            temp.replace(path)
            return data, False
        except (OSError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise
            print(f"Shard read interrupted ({type(exc).__name__}); retry {attempt+1}/{retries}",flush=True)
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def ingest_parquet_shards(open_file, review_files, metadata_files, out: Path, *,
                          category, user_fraction=.003, review_shards=None,
                          seed=42, metadata_mode="lean", batch_size=32768,
                          revision="local_fixture", repo=REPO):
    if not 0 < user_fraction <= 1:
        raise ValueError("user_fraction must be in (0,1]")
    if metadata_mode not in ("lean","rich") or batch_size < 1:
        raise ValueError("Invalid metadata mode or batch size")
    all_reviews=sorted(set(map(str, review_files)))
    metadata_files=sorted(set(map(str, metadata_files)))
    if not all_reviews or not metadata_files:
        raise ValueError("No matching review or metadata Parquet shards found")
    if review_shards is not None and not 1 <= review_shards <= len(all_reviews):
        raise ValueError(f"review_shards must be between 1 and {len(all_reviews)}")
    reviews = all_reviews
    if review_shards is not None and review_shards < len(all_reviews):
        chosen = np.sort(np.random.default_rng(seed).choice(len(all_reviews),review_shards,replace=False))
        reviews=[all_reviews[int(i)] for i in chosen]
    config={"format":CACHE_FORMAT,"repo":repo,"revision":revision,"category":category,
            "user_fraction":user_fraction,"review_files":reviews,"metadata_files":metadata_files,
            "seed":seed,"metadata_mode":metadata_mode}
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    cache=out/".hf-progress"/key
    cache.mkdir(parents=True,exist_ok=True)
    events=[]
    scanned=0
    for index, path in enumerate(reviews,1):
        result,resumed=_shard_checkpoint(cache/f"review-{index:04d}.json",
            lambda path=path:_review_shard(open_file,path,user_fraction,batch_size))
        events.extend(result["records"])
        scanned+=result["rows_scanned"]
        print(f"Reviews [{index}/{len(reviews)}] {'resumed' if resumed else 'read'} | "
              f"{scanned:,} rows scanned | {len(events):,} sampled interactions",flush=True)
    if not events:
        raise ValueError("No sampled review events. Increase user_fraction or review shard count.")
    ids={row[1] for row in events}
    products={}
    meta_scanned=0
    for index,path in enumerate(metadata_files,1):
        result,resumed=_shard_checkpoint(cache/f"meta-{index:04d}.json",
            lambda path=path:_metadata_shard(open_file,path,ids,category,metadata_mode,batch_size))
        meta_scanned+=result["rows_scanned"]
        for row in result["records"]:
            products.setdefault(row["item_id"],row)
        print(f"Metadata [{index}/{len(metadata_files)}] {'resumed' if resumed else 'read'} | "
              f"{meta_scanned:,} rows scanned | {len(products):,}/{len(ids):,} matched items",flush=True)
    complete = len(reviews)==len(all_reviews)
    source={"kind":"amazon_reviews_2023","transport":"huggingface_parquet_column_projection","category":category,
            "repo":repo,"revision":revision,"source_url":f"https://huggingface.co/datasets/{repo}",
            "currency":"USD","user_fraction":user_fraction,"review_shards_selected":len(reviews),
            "review_shards_total":len(all_reviews),"review_files":reviews,"metadata_files":metadata_files,
            "metadata_mode":metadata_mode,"review_rows_scanned":scanned,"metadata_rows_scanned":meta_scanned,
            "sampled_interactions_before_cleaning":len(events),"unique_sampled_item_ids":len(ids),
            "matched_metadata_items":len(products),"metadata_match_rate":len(products)/len(ids),
            "sampling_scope":"whole-category deterministic user sampling" if complete else "partial-shard pilot; user histories may be incomplete",
            "catalog_scope":"items observed in sampled review events; missing metadata gets placeholder",
            "source_note":f"Official Amazon Reviews 2023 {category} via Hugging Face; "
                          f"{len(reviews)}/{len(all_reviews)} review shards, {metadata_mode} metadata; "
                          + ("whole-category user sample" if complete else "partial-shard pilot (not representative of full category)"),
            "assumption":"static metadata snapshot; no aggregate ratings or review text features"}
    save_data(out,pd.DataFrame(events,columns=EVENT_COLUMNS),pd.DataFrame(list(products.values()),columns=ITEM_COLUMNS),source)
    print(f"Saved {out} (metadata match {len(products)/len(ids):.1%})",flush=True)
    if not complete:
        print("PILOT: user histories may span unscanned review shards. Do not describe this as a full-category benchmark.",flush=True)
    return source


def _resolve_shards(api, category, revision):
    """Require matching review and metadata files from one immutable revision.

    Main may contain the original JSONL files but not review Parquet shards.
    Only try the known official Parquet snapshot when the caller requests main.
    Explicit revisions are respected as-is, including for checkpoint resumption.
    """
    candidates = [revision]
    if revision == "main":
        candidates.append(PARQUET_FALLBACK_REVISION)
    checked = []
    for candidate in candidates:
        sha = api.dataset_info(REPO, revision=candidate).sha
        if not sha:
            raise RuntimeError(f"Could not resolve Hugging Face revision {candidate}")
        files = api.list_repo_files(REPO, repo_type="dataset", revision=sha)
        reviews = sorted(p for p in files if p.startswith(f"raw_review_{category}/") and p.endswith(".parquet"))
        metadata = sorted(p for p in files if p.startswith(f"raw_meta_{category}/") and p.endswith(".parquet"))
        if reviews and metadata:
            if candidate != revision:
                print(f"Main lacks matching Parquet shards for {category}; using official snapshot {sha}", flush=True)
            return sha, reviews, metadata
        checked.append(f"{sha}: {len(reviews)} reviews, {len(metadata)} metadata")
    raise ValueError(f"No matching Parquet shard pair for {category} ({'; '.join(checked)}). "
                     "Choose a revision containing both sets, or use ingest-amazon with the official JSONL files.")


def ingest_hf(category: str, out: Path, *, user_fraction=.003, review_shards=None,
              seed=42, metadata_mode="lean", revision="main", batch_size=32768):
    try:
        from huggingface_hub import HfApi, HfFileSystem
        import pyarrow.parquet  # optional dependency
    except ImportError as exc:
        raise RuntimeError('Install the streaming dependencies: python -m pip install -e ".[hf,rank]"') from exc
    if not category or not all(c.isalnum() or c in "_-" for c in category):
        raise ValueError("Use a standard Amazon category name, e.g. Electronics")
    sha, reviews, metadata = _resolve_shards(HfApi(), category, revision)
    fs=HfFileSystem()
    def open_file(path):
        # Arrow's seekable input requests byte ranges from HF instead of deliberately
        # storing whole raw shards. Block caching may fetch additional nearby bytes.
        return fs.open(f"datasets/{REPO}@{sha}/{path}","rb",block_size=2*1024*1024)
    print(f"{category} at {sha}: {len(reviews)} review and {len(metadata)} metadata shards",flush=True)
    return ingest_parquet_shards(open_file,reviews,metadata,out,category=category,user_fraction=user_fraction,
                                review_shards=review_shards,seed=seed,metadata_mode=metadata_mode,
                                batch_size=batch_size,revision=sha)
