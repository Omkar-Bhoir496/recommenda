"""Bounded, thread-safe in-process inference telemetry; no personal identifiers."""
from collections import Counter, deque
from threading import Lock
import numpy as np


class Telemetry:
    def __init__(self, window=1000):
        self.lock = Lock()
        self.latencies = deque(maxlen=window)
        self.counts = Counter()

    def record(self, latency_ms, cold_start, method):
        with self.lock:
            self.latencies.append(latency_ms)
            self.counts["requests"] += 1
            self.counts["cold_start"] += int(cold_start)
            self.counts["method:" + method] += 1

    def snapshot(self):
        with self.lock:
            vals=list(self.latencies)
            counts=dict(self.counts)
        return {"recommendation_requests":counts.get("requests",0),
                "cold_start_requests":counts.get("cold_start",0),
                "method_requests":{k.split(":",1)[1]:v for k,v in counts.items() if k.startswith("method:")},
                "latency_window_size":len(vals),
                "latency_ms":{"p50":round(float(np.percentile(vals,50)),3),
                              "p95":round(float(np.percentile(vals,95)),3)} if vals else {}}
