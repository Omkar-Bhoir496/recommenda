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
from sklearn.exceptions import NotFittedError

from .data import load_data
from .engine import Engine, PairwiseRanker, FEATURES
from .evaluate import evaluate
from .split import temporal_split, targets


def _hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def train(directory: Path, output: Path, *, seed=42, factors=32, candidate_k=80, k=10,
          max_eval_users=1000, max_rank_users=1200, threshold=4.):
    events, items, source = load_data(directory)
    train_events, validation, test, cutoffs = temporal_split(events)
    kwargs = dict(seed=seed, factors=factors, candidate_k=candidate_k, threshold=threshold)
    train_engine = Engine(**kwargs).fit(train_events, items)
    valid_targets = targets(train_events, validation, threshold)
    ranker = PairwiseRanker(seed=seed)
    status = "trained"
    try:
        ranker.fit(train_engine, valid_targets, max_users=max_rank_users)
    except NotFittedError:
        ranker = None
        status = "hybrid_fallback_no_validation_pairs"
    # Test serving profile sees validation-period history, not test events.
    history = pd.concat([train_events, validation], ignore_index=True)
    engine = Engine(**kwargs).fit(history, items)
    engine.ranker = ranker
    report = evaluate(engine, targets(history, test, threshold), k=k, max_users=max_eval_users, seed=seed)
    dataset = {"source": source, "events": len(events), "users": int(events.user_id.nunique()),
               "items": len(items), "positive_events": int((events.rating >= threshold).sum()),
               "density": float(len(events)/(events.user_id.nunique()*len(items))),
               "rating_distribution": {str(k): int(v) for k,v in events.rating.value_counts().sort_index().items()},
               "category_distribution": {str(k): int(v) for k,v in items.category.value_counts().head(15).items()},
               "fingerprints": {p: _hash_file(directory/p) for p in ("events.csv", "items.csv")}}
    output.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(json.dumps({"dataset": dataset["fingerprints"], "config": kwargs,
                                            "k": k, "max_rank_users": max_rank_users,
                                            "sklearn": sklearn.__version__}, sort_keys=True).encode()).hexdigest()[:12]
    report.update({"dataset": dataset, "split": {**cutoffs, "train_events": len(train_events),
                    "validation_events": len(validation), "test_events": len(test)},
                   "ranker": {"status": status, "pairs": ranker.pair_count if ranker else 0,
                              "feature_weights": dict(zip(FEATURES, ranker.model.coef_[0].tolist())) if ranker else {}},
                   "config": {**kwargs, "k": k, "max_eval_users": max_eval_users,
                              "max_rank_users": max_rank_users}, "model_version": version,
                   "created_utc": datetime.now(timezone.utc).isoformat(),
                   "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__}})
    bundle = {"engine": engine, "report": report}
    # Write immutable versioned artifacts and atomically switch serving pointer.
    tmp = output / f".{version}.joblib.tmp"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, output / f"{version}.joblib")
    reportfile = output / f"{version}.json"
    reportfile.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp_pointer = output / ".latest.json.tmp"
    temp_pointer.write_text(json.dumps({"model": f"{version}.joblib", "report": reportfile.name}), encoding="utf-8")
    os.replace(temp_pointer, output / "latest.json")
    return report


def load_bundle(output: Path):
    """Only load artifacts generated locally, never arbitrary uploaded pickle files."""
    pointer = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    name = pointer["model"]
    if Path(name).name != name or not name.endswith(".joblib"):
        raise ValueError("Invalid artifact pointer")
    return joblib.load(output / name)
