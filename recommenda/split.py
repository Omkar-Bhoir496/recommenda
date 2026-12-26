"""Global chronological splits and held-out positive targets."""
from __future__ import annotations
import numpy as np
import pandas as pd


def temporal_split(events: pd.DataFrame, train_fraction=.65, validation_fraction=.15):
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("Invalid split fractions")
    times = np.sort(events.timestamp.unique())
    if len(times) < 3:
        raise ValueError("Need at least three distinct timestamps")
    a = max(1, min(len(times)-2, int(len(times) * train_fraction)))
    b = max(a+1, min(len(times)-1, int(len(times) * (train_fraction + validation_fraction))))
    cutoff1, cutoff2 = int(times[a]), int(times[b])
    train = events[events.timestamp < cutoff1].copy()
    val = events[(events.timestamp >= cutoff1) & (events.timestamp < cutoff2)].copy()
    test = events[events.timestamp >= cutoff2].copy()
    return train, val, test, {"validation_start": cutoff1, "test_start": cutoff2}


def targets(previous: pd.DataFrame, future: pd.DataFrame, threshold=4.0):
    seen = previous.groupby("user_id").item_id.agg(set).to_dict()
    positives = future[future.rating >= threshold].groupby("user_id").item_id.agg(set)
    return {str(u): relevant - seen.get(u, set()) for u, relevant in positives.items()
            if relevant - seen.get(u, set())}
