"""FastAPI application with a same-origin frontend and persistent preferences."""
from __future__ import annotations
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .feedback import FeedbackStore
from .telemetry import Telemetry
from .train import load_bundle

Method = Literal["popularity", "collaborative", "content", "factorization", "hybrid", "ranked"]


class Feedback(BaseModel):
    user_id: str = Field(min_length=1, max_length=150)
    item_id: str = Field(min_length=1, max_length=150)
    action: Literal["like", "hide", "clear"]


def create_app(artifact_dir: Path | None = None, db_path: Path | None = None, bundle=None):
    directory = artifact_dir or Path(os.getenv("RECOMMENDA_ARTIFACTS", "artifacts"))
    app = FastAPI(title="Recommenda", version="1.0.0", description="Local-first two-stage recommendation API")
    if bundle is None:
        try:
            bundle = load_bundle(directory)
        except FileNotFoundError:
            bundle = None
    store = FeedbackStore(db_path or directory / "feedback.sqlite")
    web = Path(__file__).parent / "web"
    telemetry = Telemetry()

    @lru_cache(maxsize=256)
    def cached_recommendations(user_id, k, method, liked, hidden):
        engine, _ = state()
        return engine.recommend(user_id,k=k,method=method,liked=liked,hidden=hidden)


    def state():
        if bundle is None:
            raise HTTPException(503, "No model loaded. Run recommenda demo or train, then restart the server.")
        return bundle["engine"], bundle["report"]

    @app.get("/api/health")
    def health():
        return {"status": "ready" if bundle else "model_missing", "version": bundle["report"]["model_version"] if bundle else None}

    @app.get("/api/overview")
    def overview():
        engine, report = state()
        profiles = []
        for user in engine.users[:100]:
            history, _ = engine.history(user)
            interests = Counter(str(engine.categories[i]) for i in history)
            profiles.append({"id": user, "interactions": len(engine.seen.get(user, [])),
                             "positive_interactions": int(len(history)),
                             "interests": [category for category, _ in interests.most_common(2)]})
        return {"dataset": report["dataset"], "split": report["split"], "version": report["model_version"],
                "ranker": report["ranker"], "categories": sorted(set(engine.categories.tolist())),
                "users": profiles}

    @app.get("/api/monitoring")
    def monitoring():
        state()
        info=cached_recommendations.cache_info()
        return {**telemetry.snapshot(),"cache":{"hits":info.hits,"misses":info.misses,
                                               "current_size":info.currsize,"max_size":info.maxsize}}

    @app.get("/api/benchmark")
    def benchmark():
        return state()[1]

    @app.get("/api/catalog")
    def catalog(q: str = Query("", max_length=150), category: str = Query("", max_length=150),
                limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)):
        engine, _ = state()
        data = engine.items
        if category:
            data = data[data.category == category]
        if q:
            match = (data.title + " " + data.category + " " + data.description).str.contains(q, case=False, regex=False)
            data = data[match]
        total = len(data)
        records = []
        for _, row in data.iloc[offset:offset+limit].iterrows():
            records.append({"item_id": str(row.item_id), "title": str(row.title), "category": str(row.category),
                            "description": str(row.description)[:500], "price": float(row.price) if pd.notna(row.price) else None,
                            "image_url": str(row.image_url)})
        return {"items": records, "total": total, "offset": offset, "limit": limit}

    @app.get("/api/recommendations/{user_id}")
    def recommendations(user_id: str, k: int = Query(12, ge=1, le=100), method: Method = "ranked"):
        engine, report = state()
        if len(user_id) > 150:
            raise HTTPException(422, "User ID too long")
        feedback = store.get(user_id)
        begin = time.perf_counter()
        items = cached_recommendations(user_id, k, method, tuple(feedback["liked"]), tuple(feedback["hidden"]))
        history, _ = engine.history(user_id, feedback["liked"], feedback["hidden"])
        latency_ms=(time.perf_counter()-begin)*1000
        telemetry.record(latency_ms,not len(history),method)
        return {"items": items, "user_id": user_id, "method": method, "selected_ranker":report["ranker"].get("selected","pairwise"), "history_size": int(len(history)),
                "cold_start": not len(history), "model_version": report["model_version"],
                "latency_ms": round(latency_ms, 3), "feedback": feedback}

    @app.post("/api/feedback")
    def feedback(payload: Feedback):
        engine, _ = state()
        if payload.item_id not in engine.item_index:
            raise HTTPException(404, "Unknown item")
        store.set(payload.user_id, payload.item_id, payload.action)
        return {"status": "saved", **store.get(payload.user_id)}

    @app.get("/api/feedback/{user_id}")
    def current_feedback(user_id: str):
        state()
        if len(user_id) > 150:
            raise HTTPException(422, "User ID too long")
        return store.get(user_id)

    app.mount("/static", StaticFiles(directory=web), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(web / "index.html")

    return app


def app_factory():
    return create_app()
