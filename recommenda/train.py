"""Reproducible fit/evaluate/save workflow with untouched test labels."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import load_data
from .engine import Engine
from .ranking import select_ranker
from .evaluate import evaluate
from .split import temporal_split, targets


def _hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def train(directory: Path, output: Path, *, seed=42, factors=32, candidate_k=80, k=10,
          max_eval_users=1000, max_rank_users=1200, threshold=4., catalog_policy="observed", use_lambdamart=False):
    events, items, source = load_data(directory)
    train_events, validation, test, cutoffs = temporal_split(events)
    kwargs = dict(seed=seed, factors=factors, candidate_k=candidate_k, threshold=threshold)
    if catalog_policy not in ("observed", "static"):
        raise ValueError("catalog_policy must be observed or static")
    def available(history):
        return items[items.item_id.isin(history.item_id.unique())] if catalog_policy == "observed" else items
    train_engine = Engine(**kwargs).fit(train_events, available(train_events))
    valid_targets = targets(train_events, validation, threshold)
    ranker, ranker_info = select_ranker(train_engine, valid_targets, seed=seed, max_users=max_rank_users,
                                        k=k, use_lambdamart=use_lambdamart)
    # Test serving profile sees validation-period history, not test events.
    history = pd.concat([train_events, validation], ignore_index=True)
    engine = Engine(**kwargs).fit(history, available(history))
    engine.ranker = ranker
    report = evaluate(engine, targets(history, test, threshold), k=k, max_users=max_eval_users, seed=seed)
    dataset = {"source": source, "events": len(events), "users": int(events.user_id.nunique()),
               "items": len(items), "validation_catalog_items": len(train_engine.items),
               "serving_catalog_items": len(engine.items), "positive_events": int((events.rating >= threshold).sum()),
               "density": float(len(events)/(events.user_id.nunique()*len(items))),
               "rating_distribution": {str(k): int(v) for k,v in events.rating.value_counts().sort_index().items()},
               "category_distribution": {str(k): int(v) for k,v in items.category.value_counts().head(15).items()},
               "fingerprints": {p: _hash_file(directory/p) for p in ("events.csv", "items.csv")}}
    output.mkdir(parents=True, exist_ok=True)
    code_fingerprint = hashlib.sha256("".join(_hash_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))).encode()).hexdigest()
    config = {**kwargs, "k": k, "max_eval_users": max_eval_users, "max_rank_users": max_rank_users,
              "catalog_policy": catalog_policy, "use_lambdamart": use_lambdamart}
    version = hashlib.sha256(json.dumps({"dataset": dataset["fingerprints"], "config": config,
                                            "code":code_fingerprint,"ranker":ranker_info["selected"],
                                            "sklearn": sklearn.__version__},sort_keys=True).encode()).hexdigest()[:12]
    report.update({"dataset": dataset, "split": {**cutoffs, "train_events": len(train_events),
                    "validation_events": len(validation), "test_events": len(test)},
                   "ranker": ranker_info, "config": config, "model_version": version,
                   "code_fingerprint": code_fingerprint,
                   "created_utc": datetime.now(timezone.utc).isoformat(),
                   "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__}})
    bundle = {"engine": engine, "report": report}
    # Write immutable versioned artifacts and atomically switch serving pointer.
    run_id = version + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    tmp = output / f".{run_id}.joblib.tmp"
    joblib.dump(bundle, tmp, compress=3)
    model_file = output / f"{run_id}.joblib"
    os.replace(tmp, model_file)
    reportfile = output / f"{run_id}.json"
    reportfile.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp_pointer = output / ".latest.json.tmp"
    temp_pointer.write_text(json.dumps({"model": model_file.name, "report": reportfile.name}), encoding="utf-8")
    os.replace(temp_pointer, output / "latest.json")
    return report


def load_bundle(output: Path):
    """Only load artifacts generated locally, never arbitrary uploaded pickle files."""
    pointer = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    name = pointer["model"]
    if Path(name).name != name or not name.endswith(".joblib"):
        raise ValueError("Invalid artifact pointer")
    return joblib.load(output / name)
