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
    total_targets = sum(len(v) for v in target_map.values())
    total_eligible_targets = total_targets - outside_catalog
    eligible = {u: v for u, v in eligible.items() if v}
    users = np.array(sorted(eligible), dtype=object)
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    metrics = {m: [] for m in METHODS}
    covered = {m: set() for m in METHODS}
    segment = {"cold": {m: [] for m in METHODS}, "warm": {m: [] for m in METHODS}}
    latency, candidate_recall = [], []
    candidate_recall_segments = {"warm": [], "cold": []}
    catalog_adjusted = {m: [] for m in METHODS}
    counts = np.asarray(getattr(engine, "positive_counts", np.ones(len(engine.item_ids))))
    popularity_prob = (counts + 1) / (counts.sum() + len(counts))
    novelty = {m: [] for m in METHODS}
    category_diversity = {m: [] for m in METHODS}
    for u in users:
        start = time.perf_counter()
        orders, candidates, _ = engine.method_orders(u, k=k)
        latency.append((time.perf_counter()-start)*1000)
        relevant = eligible[u]
        candidate_recall.append(len(relevant.intersection(candidates.indices)) / len(relevant))
        hist, _ = engine.history(u)
        group = "warm" if len(hist) else "cold"
        candidate_recall_segments[group].append(candidate_recall[-1])
        for m in METHODS:
            result = ranking_metrics(orders[m], relevant, k)
            metrics[m].append(result)
            catalog_adjusted[m].append(len(set(orders[m]).intersection(relevant)) / len(target_map[u]))
            if len(orders[m]):
                novelty[m].append(float(np.mean(-np.log2(popularity_prob[orders[m]]))))
                category_diversity[m].append(len(set(engine.categories[orders[m]])) / len(orders[m]))
            segment[group][m].append(result)
            covered[m].update(orders[m])
    def aggregate(rows):
        return {key: round(float(np.mean([r[key] for r in rows])), 6)
                for key in ("precision", "recall", "ndcg", "map", "hit_rate")} if rows else {}
    paired = np.array([r["ndcg"] - p["ndcg"] for r,p in zip(metrics["ranked"],metrics["popularity"])])
    interval = None
    if len(paired) >= 2:
        draws = np.random.default_rng(seed).choice(paired,size=(500,len(paired)),replace=True).mean(axis=1)
        interval = {"mean_difference":round(float(paired.mean()),6),
                    "percentile_95_ci":[round(float(x),6) for x in np.percentile(draws,[2.5,97.5])],
                    "method":"paired nonparametric bootstrap (500 resamples, evaluated users)"}
    return {"k": k, "eligible_users": len(eligible), "evaluated_users": len(users),
            "target_users": len(target_map),"target_positives":total_targets,"eligible_target_positives":total_eligible_targets,
            "catalog_target_coverage":round(total_eligible_targets/total_targets,6) if total_targets else None,
            "ranked_vs_popularity_ndcg":interval,
            "out_of_catalog_positives_all_users": outside_catalog,
            "candidate_recall": round(float(np.mean(candidate_recall)), 6) if candidate_recall else None,
            "candidate_recall_by_segment": {group: round(float(np.mean(values)), 6) if values else None
                                            for group, values in candidate_recall_segments.items()},
            "latency_ms_all_methods": {"p50": round(float(np.percentile(latency, 50)), 3),
                                       "p95": round(float(np.percentile(latency, 95)), 3)} if latency else {},
            "models": {m: {**aggregate(metrics[m]), "catalog_coverage": round(len(covered[m])/len(engine.item_ids), 6),
                             "recall_including_unavailable_targets":round(float(np.mean(catalog_adjusted[m])),6) if catalog_adjusted[m] else None,
                             "novelty_bits":round(float(np.mean(novelty[m])),6) if novelty[m] else None,
                             "category_diversity":round(float(np.mean(category_diversity[m])),6) if category_diversity[m] else None}
                       for m in METHODS},
            "segments": {group: {"users": len(models["popularity"]), "models": {m: aggregate(rows) for m, rows in models.items()}}
                         for group, models in segment.items()}}
