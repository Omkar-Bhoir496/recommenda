"""Validation-only candidate learning and ranker selection.

The gradient-boosted pointwise comparator is always available in sklearn.
LightGBM LambdaMART is optional and trained with complete per-user query groups.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from .engine import WEIGHTS, FEATURES
from .evaluate import ranking_metrics


@dataclass
class Query:
    features: np.ndarray
    labels: np.ndarray
    relevant_count: int
    indices: np.ndarray


def make_queries(engine, targets, seed=42, max_users=1200):
    rng = np.random.default_rng(seed)
    # A cold-start user cannot supply personalized validation features.
    # Filter using the training history and availability before applying
    # the compute cap; otherwise sparse datasets waste nearly all ranker slots.
    eligible = []
    for user in sorted(targets):
        row = engine.user_index.get(str(user))
        if row is None or engine.matrix.indptr[row] == engine.matrix.indptr[row+1]:
            continue
        if any(item in engine.item_index for item in targets[user]):
            eligible.append(user)
    users = np.array(eligible, dtype=object)
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    result = []
    for u in users:
        f, allowed, size = engine.feature_matrix(u)
        if not size:
            continue
        batch = engine.candidate_batch(f, allowed, size)
        relevant = {engine.item_index[i] for i in targets[u] if i in engine.item_index}
        if not relevant:
            continue
        labels = np.isin(batch.indices, list(relevant)).astype(np.int8)
        if len(labels):
            result.append(Query(batch.features, labels, len(relevant), batch.indices))
    return result


class LinearPairwise:
    def __init__(self, seed=42):
        self.seed = seed
        self.model = LogisticRegression(fit_intercept=False, C=2., max_iter=500, random_state=seed)
        self.pair_count = 0

    def fit(self, queries):
        rng = np.random.default_rng(self.seed)
        diffs = []
        weights = []
        for q in queries:
            pos, neg = np.flatnonzero(q.labels), np.flatnonzero(~q.labels.astype(bool))
            if not len(pos) or not len(neg):
                continue
            pairs = []
            for p in pos:
                take = rng.choice(neg, min(8,len(neg)), replace=False)
                pairs.extend(q.features[p] - q.features[take])
            diffs.extend(pairs)
            weights.extend([1. / len(pairs)] * len(pairs))
        if not diffs:
            raise NotFittedError("no valid pairs")
        d = np.asarray(diffs)
        w = np.asarray(weights)
        w /= w.mean()
        self.model.fit(np.vstack((d,-d)), np.r_[np.ones(len(d)),np.zeros(len(d))], sample_weight=np.r_[w,w])
        self.pair_count = len(d)
        return self

    def score(self,f):
        return self.model.decision_function(f) if len(f) else np.array([])


class BoostedRanker:
    def __init__(self, seed=42):
        self.model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=15, learning_rate=.08,
                                                     min_samples_leaf=15, l2_regularization=1.,
                                                     early_stopping=False, random_state=seed)

    def fit(self, queries):
        if not queries:
            raise NotFittedError("no queries")
        x = np.vstack([q.features for q in queries])
        y = np.concatenate([q.labels for q in queries])
        if len(np.unique(y)) < 2:
            raise NotFittedError("no positive/negative examples")
        # Equal total query influence; rebalance positives vs unobserved within query.
        weights = []
        for q in queries:
            p, n = int(q.labels.sum()), len(q.labels)-int(q.labels.sum())
            if p and n:
                weights.extend(np.where(q.labels, .5/p, .5/n))
            else:
                weights.extend(np.full(len(q.labels),1./len(q.labels)))
        w = np.asarray(weights)
        self.model.fit(x,y,sample_weight=w/w.mean())
        return self

    def score(self,f):
        return self.model.decision_function(f) if len(f) else np.array([])


class LambdaMARTRanker:
    def __init__(self, seed=42):
        from lightgbm import LGBMRanker
        self.model = LGBMRanker(objective="lambdarank", n_estimators=90, learning_rate=.06,
                                num_leaves=15, min_child_samples=15, reg_lambda=1., random_state=seed,
                                n_jobs=1, verbosity=-1, lambdarank_truncation_level=15,
                                deterministic=True, force_col_wise=True)

    def fit(self, queries):
        groups = [q for q in queries if q.labels.any() and not q.labels.all()]
        if not groups:
            raise NotFittedError("no nontrivial query groups")
        self.model.fit(np.vstack([q.features for q in groups]), np.concatenate([q.labels for q in groups]),
                       group=[len(q.labels) for q in groups])
        return self

    def score(self,f):
        return self.model.predict(f) if len(f) else np.array([])


def _ndcg(queries, ranker, k):
    vals=[]
    for q in queries:
        scores = ranker.score(q.features) if ranker else q.features @ WEIGHTS
        order = np.lexsort((q.indices,-scores))[:k]
        # IDCG includes retrievable *and unretrieved* eligible validation positives.
        dcg = (q.labels[order] / np.log2(np.arange(2,len(order)+2))).sum()
        idcg = np.sum(1 / np.log2(np.arange(2,min(q.relevant_count,k)+2)))
        vals.append(float(dcg/idcg))
    return float(np.mean(vals)) if vals else None


def select_ranker(engine, targets, seed=42, max_users=1200, k=10, use_lambdamart=False):
    queries = make_queries(engine, targets, seed, max_users)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(queries))
    if len(queries) < 8:
        try:
            ranker=LinearPairwise(seed).fit(queries)
            return ranker, {"status":"trained", "selected":"pairwise", "selection":"too_few_validation_queries",
                            "fit_queries":len(queries),"selection_queries":0,"pairs":ranker.pair_count,
                            "feature_weights":dict(zip(FEATURES,ranker.model.coef_[0].tolist()))}
        except NotFittedError:
            return None, {"status":"hybrid_fallback_no_validation_pairs","selected":"hybrid","pairs":0,
                          "fit_queries":len(queries),"selection_queries":0,"validation_ndcg":{}}
    n_hold = max(2,int(len(queries)*.25))
    hold = [queries[i] for i in order[:n_hold]]
    fitting = [queries[i] for i in order[n_hold:]]
    factories = {"pairwise":LinearPairwise, "boosted":BoostedRanker}
    if use_lambdamart:
        factories["lambdamart"] = LambdaMARTRanker
    scores={"hybrid":_ndcg(hold,None,k)}
    skipped={}
    candidate_positive_groups = sum(bool(q.labels.any()) for q in queries)
    for name, factory in factories.items():
        try:
            fitted = factory(seed).fit(fitting)
            scores[name] = _ndcg(hold,fitted,k)
        except (NotFittedError, ImportError) as exc:
            skipped[name] = str(exc)
    # Choose using the validation subset, never test results. Hybrid wins ties.
    chosen = max(scores,key=scores.get)
    ranker = factories[chosen](seed).fit(queries) if chosen!="hybrid" else None
    meta={"status":"trained" if ranker else "hybrid_selected_on_validation", "selected":chosen,
          "selection":"held-out validation query groups; refit winner on all validation queries",
          "fit_queries":len(fitting),"selection_queries":len(hold),"refit_queries":len(queries),
          "validation_ndcg":{key:round(val,6) for key,val in scores.items()},
          "skipped":skipped,"pairs":getattr(ranker,"pair_count",0),
          "validation_queries_with_retrieved_positives":candidate_positive_groups,
          "selection_queries_with_retrieved_positives":sum(bool(q.labels.any()) for q in hold),
          "sampling":"warm users with at least one available target, sampled before feature computation"}
    if isinstance(ranker,LinearPairwise):
        meta["feature_weights"]=dict(zip(FEATURES,ranker.model.coef_[0].tolist()))
    return ranker, meta
