"""Full-catalog eligible-target ranking metrics (not sampled negatives)."""
from __future__ import annotations
import time
import numpy as np
from .engine import METHODS


def ranking_metrics(recommended, relevant, k):
    ranked = list(recommended)[:k]
    hits = np.array([i in relevant for i in ranked], dtype=float)
    n_hits = int(hits.sum())
    dcg = float(np.sum(hits / np.log2(np.arange(2, len(ranked)+2))))
    ideal = min(len(relevant), k)
    idcg = float(np.sum(1 / np.log2(np.arange(2, ideal+2))))
    ap = float(np.sum((np.cumsum(hits) / np.arange(1, len(hits)+1)) * hits) / ideal) if ideal else 0.
    return {"precision": n_hits / k, "recall": n_hits / len(relevant) if relevant else 0.,
            "ndcg": dcg / idcg if idcg else 0., "map": ap, "hit_rate": float(n_hits > 0)}


def evaluate(engine, target_map, k=10, max_users=1000, seed=42):
    rng = np.random.default_rng(seed)
    eligible = {u: {engine.item_index[i] for i in items if i in engine.item_index}
                for u, items in target_map.items()}
    outside_catalog = sum(len(target_map[u])-len(items) for u, items in eligible.items())
    eligible = {u: v for u, v in eligible.items() if v}
    users = np.array(sorted(eligible), dtype=object)
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    metrics = {m: [] for m in METHODS}
    covered = {m: set() for m in METHODS}
    segment = {"cold": {m: [] for m in METHODS}, "warm": {m: [] for m in METHODS}}
    latency, candidate_recall = [], []
    for u in users:
        start = time.perf_counter()
        orders, candidates, _ = engine.method_orders(u, k=k)
        latency.append((time.perf_counter()-start)*1000)
        relevant = eligible[u]
        candidate_recall.append(len(relevant.intersection(candidates.indices)) / len(relevant))
        hist, _ = engine.history(u)
        group = "warm" if len(hist) else "cold"
        for m in METHODS:
            result = ranking_metrics(orders[m], relevant, k)
            metrics[m].append(result)
            segment[group][m].append(result)
            covered[m].update(orders[m])
    def aggregate(rows):
        return {key: round(float(np.mean([r[key] for r in rows])), 6)
                for key in ("precision", "recall", "ndcg", "map", "hit_rate")} if rows else {}
    return {"k": k, "eligible_users": len(eligible), "evaluated_users": len(users),
            "out_of_catalog_positives_all_users": outside_catalog,
            "candidate_recall": round(float(np.mean(candidate_recall)), 6) if candidate_recall else None,
            "latency_ms_all_methods": {"p50": round(float(np.percentile(latency, 50)), 3),
                                       "p95": round(float(np.percentile(latency, 95)), 3)} if latency else {},
            "models": {m: {**aggregate(metrics[m]), "catalog_coverage": round(len(covered[m])/len(engine.item_ids), 6)}
                       for m in METHODS},
            "segments": {group: {"users": len(models["popularity"]), "models": {m: aggregate(rows) for m, rows in models.items()}}
                         for group, models in segment.items()}}
