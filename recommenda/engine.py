"""Sparse candidate retrieval and supervised pairwise ranking.

Exact catalog scans are intentional in this local-first prototype. No dense
item-by-item similarity matrix is materialized.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as l2_normalize

METHODS = ("popularity", "collaborative", "content", "factorization", "hybrid", "ranked")
FEATURES = ("popularity", "collaborative", "content", "factorization", "category_affinity", "history_size")
WEIGHTS = np.array([.12, .27, .30, .23, .08, 0.0])


@dataclass
class CandidateBatch:
    indices: np.ndarray
    features: np.ndarray


def _scale(values):
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0., posinf=0., neginf=0.)
    values = np.maximum(values, 0.)
    maximum = values.max(initial=0.)
    return values / maximum if maximum > 0 else values


def _top(scores, allowed, k, popularity=None):
    """Deterministic top-k; prefer popular items when personalized scores tie."""
    ids = np.flatnonzero(allowed)
    if not len(ids):
        return ids
    keys = (ids, -scores[ids]) if popularity is None else (ids, -popularity[ids], -scores[ids])
    return ids[np.lexsort(keys)[:k]]


class Engine:
    def __init__(self, factors=32, candidate_k=80, threshold=4., seed=42):
        if factors < 1 or candidate_k < 1 or not 1 <= threshold <= 5:
            raise ValueError("Invalid engine configuration")
        self.factors, self.candidate_k, self.threshold, self.seed = factors, candidate_k, threshold, seed
        self.ranker = None

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame):
        self.items = items.sort_values("item_id").reset_index(drop=True).copy()
        self.item_ids = self.items.item_id.astype(str).tolist()
        self.item_index = {i: n for n, i in enumerate(self.item_ids)}
        self.users = sorted(interactions.user_id.astype(str).unique())
        self.user_index = {u: n for n, u in enumerate(self.users)}
        self.seen = {str(u): {self.item_index[str(i)] for i in vals if str(i) in self.item_index}
                     for u, vals in interactions.groupby("user_id").item_id}
        positive = interactions[(interactions.rating >= self.threshold) & interactions.item_id.isin(self.item_index)]
        rows = positive.user_id.astype(str).map(self.user_index).to_numpy(dtype=int)
        cols = positive.item_id.astype(str).map(self.item_index).to_numpy(dtype=int)
        # Implicit confidence distinguishes positive ratings without treating missing as dislike.
        vals = (1. + (positive.rating.to_numpy(dtype=float) - self.threshold) / 2.)
        self.matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.users), len(self.items)), dtype=np.float32)
        self.positive_counts = np.asarray((self.matrix > 0).sum(axis=0)).ravel()
        self.pop = _scale(np.log1p(self.positive_counts))
        self.item_vectors = l2_normalize(self.matrix.T.tocsr(), norm="l2", axis=1)
        text = (self.items.title + " " + self.items.category + " " + self.items.category + " " + self.items.description).tolist()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=18000, sublinear_tf=True,
                                          token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        try:
            self.content = self.vectorizer.fit_transform(text).tocsr()
        except ValueError:
            self.content = self.vectorizer.fit_transform(["item placeholder"] * len(text)).tocsr()
        n_components = min(self.factors, self.matrix.shape[0]-1, self.matrix.shape[1]-1)
        self.svd = None
        self.latent = None
        if n_components >= 1 and self.matrix.nnz:
            self.svd = TruncatedSVD(n_components=n_components, random_state=self.seed, n_iter=7).fit(self.matrix)
            self.latent = l2_normalize(self.svd.components_.T)
        self.categories = self.items.category.to_numpy()
        self.ranker = None
        return self

    def history(self, user_id, liked: Iterable[str] = (), hidden: Iterable[str] = ()):
        base = self.user_index.get(str(user_id))
        positive = set(self.matrix[base].indices) if base is not None else set()
        liked_ids = {self.item_index[i] for i in liked if i in self.item_index}
        hidden_ids = {self.item_index[i] for i in hidden if i in self.item_index}
        positive = (positive | liked_ids) - hidden_ids
        seen = self.seen.get(str(user_id), set()) | liked_ids | hidden_ids
        return np.array(sorted(positive), dtype=int), seen

    def feature_matrix(self, user_id, liked=(), hidden=()):
        history, seen = self.history(user_id, liked, hidden)
        n = len(self.item_ids)
        cf = np.zeros(n)
        content = np.zeros(n)
        factor = np.zeros(n)
        affinity = np.zeros(n)
        if history.size:
            profile = sparse.csr_matrix(self.item_vectors[history].sum(axis=0))
            cf = (self.item_vectors @ l2_normalize(profile).T).toarray().ravel()
            text_profile = sparse.csr_matrix(self.content[history].sum(axis=0))
            content = (self.content @ l2_normalize(text_profile).T).toarray().ravel()
            if self.latent is not None:
                v = self.latent[history].mean(axis=0)
                norm = np.linalg.norm(v)
                factor = self.latent @ (v / norm) if norm else factor
            cats, counts = np.unique(self.categories[history], return_counts=True)
            for cat, count in zip(cats, counts):
                affinity[self.categories == cat] = count / history.size
        features = np.column_stack((self.pop, _scale(cf), _scale(content), _scale(factor), affinity,
                                    np.full(n, np.log1p(history.size))))
        allowed = np.ones(n, dtype=bool)
        if seen:
            allowed[list(seen)] = False
        return features, allowed, int(history.size)

    def candidate_batch(self, features, allowed, history_size, minimum_k=0):
        cutoff = max(self.candidate_k, minimum_k)
        if not history_size:
            ids = _top(features[:, 0], allowed, cutoff)
        else:
            pop = features[:, 0]
            lists = [_top(features[:, j], allowed, cutoff, popularity=pop) for j in range(4)]
            # Retrieve popular items in the shopper's preferred categories, and
            # content matches with a popularity prior. Both use history only.
            for extra in (pop * features[:, 4], pop * features[:, 2]):
                if np.any(extra[allowed] > 0):
                    lists.append(_top(extra, allowed & (extra > 0), cutoff, popularity=pop))
            ids = np.unique(np.concatenate(lists))
        return CandidateBatch(ids, features[ids])

    def method_orders(self, user_id, *, k=10, liked=(), hidden=()):
        if k < 1:
            raise ValueError("k must be positive")
        f, allowed, size = self.feature_matrix(user_id, liked, hidden)
        if not size:
            order = _top(f[:, 0], allowed, k)
            batch = self.candidate_batch(f, allowed, size, minimum_k=k)
            return {m: order for m in METHODS}, batch, f
        orders = {m: _top(f[:, j], allowed, k, popularity=f[:, 0]) for j, m in enumerate(METHODS[:4])}
        batch = self.candidate_batch(f, allowed, size, minimum_k=k)
        hybrid = batch.features @ WEIGHTS
        orders["hybrid"] = batch.indices[np.lexsort((batch.indices, -batch.features[:, 0], -hybrid))[:k]]
        # Ranker receives only the union of retrieved candidates.
        learned = self.ranker.score(batch.features) if self.ranker else hybrid
        orders["ranked"] = batch.indices[np.lexsort((batch.indices, -batch.features[:, 0], -learned))[:k]]
        return orders, batch, f

    def recommend(self, user_id, k=10, method="ranked", liked=(), hidden=()):
        if method not in METHODS:
            raise ValueError(f"Unknown recommendation method {method}")
        if k < 1:
            raise ValueError("k must be positive")
        f, allowed, size = self.feature_matrix(user_id, liked, hidden)
        if not size or method == "popularity":
            order = _top(f[:, 0], allowed, k)
        elif method in METHODS[1:4]:
            order = _top(f[:, METHODS.index(method)], allowed, k, popularity=f[:, 0])
        else:
            batch = self.candidate_batch(f, allowed, size, minimum_k=k)
            score = (self.ranker.score(batch.features) if method == "ranked" and self.ranker else batch.features @ WEIGHTS)
            order = batch.indices[np.lexsort((batch.indices, -batch.features[:, 0], -score))[:k]]
        history, _ = self.history(user_id, liked, hidden)
        result = []
        for rank, idx in enumerate(order, 1):
            scores = f[idx]
            if not len(history):
                reason = "Popular with other shoppers"
            elif method == "popularity" or (method == "ranked" and getattr(self.ranker, "is_popularity", False)):
                reason = "Popular with other shoppers"
            elif not np.any(scores[1:5]):
                reason = "Limited personalized evidence; eligible catalog item"
            elif method == "collaborative":
                reason = "Shoppers with related interests interacted with this item"
            elif method == "content":
                reason = "Product details resemble items in your preference history"
            elif method == "factorization":
                reason = "Latent interaction patterns resemble your history"
            else:
                signal = int(np.argmax(scores[:5] * WEIGHTS[:5]))
                reason = ["Popular with other shoppers", "Related shopper interactions",
                          "Similar product details", "Related latent preferences",
                          "Matches a category in your history"][signal]
            entry = self.items.iloc[idx]
            result.append({"rank": rank, "item_id": str(entry.item_id), "title": str(entry.title),
                           "category": str(entry.category), "description": str(entry.description)[:500],
                           "price": float(entry.price) if pd.notna(entry.price) else None,
                           "image_url": str(entry.image_url), "reason": reason,
                           "signals": {name: round(float(v), 4) for name, v in zip(FEATURES[:5], scores[:5])}})
        return result


class PairwiseRanker:
    """Learn linear preference scores from positive-vs-unobserved candidate pairs.

    Logistic regression on feature differences directly optimizes pairwise
    ordering; it is not a calibrated purchase-probability model.
    """
    def __init__(self, seed=42):
        self.seed = seed
        self.model = LogisticRegression(fit_intercept=False, C=2., max_iter=500, random_state=seed)
        self.pair_count = 0

    def fit(self, engine: Engine, relevant: dict, max_users=1200, negatives_per_positive=8):
        from sklearn.exceptions import NotFittedError
        rng = np.random.default_rng(self.seed)
        users = np.array(sorted(relevant), dtype=object)
        if len(users) > max_users:
            users = np.sort(rng.choice(users, max_users, replace=False))
        differences = []
        for user in users:
            features, allowed, size = engine.feature_matrix(user)
            batch = engine.candidate_batch(features, allowed, size)
            positives = {engine.item_index[i] for i in relevant[user] if i in engine.item_index}
            p = np.array([j for j, idx in enumerate(batch.indices) if idx in positives], dtype=int)
            n = np.array([j for j, idx in enumerate(batch.indices) if idx not in positives], dtype=int)
            if not size or not p.size or not n.size:
                continue
            for pos in p:
                for neg in rng.choice(n, min(negatives_per_positive, len(n)), replace=False):
                    differences.append(batch.features[pos] - batch.features[neg])
        if not differences:
            raise NotFittedError("No positive/negative validation candidate pairs; use hybrid fallback.")
        d = np.asarray(differences)
        self.model.fit(np.vstack((d, -d)), np.r_[np.ones(len(d)), np.zeros(len(d))])
        self.pair_count = len(d)
        return self

    def score(self, features):
        if not len(features):
            return np.array([], dtype=float)
        return self.model.decision_function(features)
