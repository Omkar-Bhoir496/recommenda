# Amazon Electronics — development benchmark

**Provenance:** aggregate results reported by the project author from the Windows local pipeline, not independently rerun in this workspace. No raw review records, user IDs or model binaries are included. The source is the McAuley Lab Amazon Reviews 2023 Electronics Parquet snapshot `758b2e8f09ca2239eeac8fb9cd9ea83d19785f7a`.

## Dataset and protocol

| Property | Value |
|---|---:|
| Review shards scanned | 34/34 |
| Raw review rows scanned | 43,886,944 |
| Raw metadata rows scanned | 1,610,012 |
| Deterministic whole-user sampling fraction | 0.003 |
| Sampled interactions before cleaning | 132,965 |
| Unique matching product IDs | 71,417 |
| Observed metadata match | 100% |
| Evaluated users with eligible targets | 500 |
| Warm / cold evaluated users | 213 / 287 |
| Target catalog coverage | 34.307% |

Both experiments used seed 42, 24 SVD factors, observed-catalog policy,
top-10 evaluation, chronological train/validation/test splits, and the same
dataset and evaluation cap. The initial version used 80 candidates per
retriever and at most 500 warm validation queries. The optimized version used
250 candidates per retriever, extra popularity-weighted category/content
retrieval, popularity tie breaks, validation-only popularity comparisons and
prior blends, and at most 1,500 warm validation queries. This is a combined
intervention, **not an ablation** identifying which individual change helped.

## Measured results

| Test metric | Original (cdb3e8d6ebf5) | Optimized (14cb317767ff) |
|---|---:|---:|
| Candidate recall | 0.084138 | 0.148271 |
| Popularity NDCG@10 | 0.013125 | 0.013125 |
| Collaborative NDCG@10 | 0.007101 | 0.008629 |
| Content NDCG@10 | 0.008328 | 0.008328 |
| SVD NDCG@10 | 0.009101 | 0.009101 |
| Hybrid NDCG@10 | 0.009431 | 0.009343 |
| Selected boosted ranker NDCG@10 | 0.010523 | 0.008040 |
| Selected ranker Recall@10 | 0.026667 | 0.018667 |
| Selected ranker hit rate | 0.030 | 0.022 |
| Paired NDCG difference vs popularity | -0.002602 | -0.005085 |
| Paired bootstrap 95% interval | [-0.004945, -0.000549] | [-0.009535, -0.000918] |

Optimized warm/cold candidate recall: 0.186083 / 0.120209. Optimized
offline all-method computation latency: p50 13.125 ms, p95 111.95 ms
on the author's laptop. These are not HTTP or production-service latencies.

Relative candidate recall increased by approximately 76.2% (absolute
+6.41 percentage points), but selected ranking NDCG and recall declined.
The boosted ranker won the optimized held-out validation comparison
(0.053355 vs popularity 0.022055), but this did not generalize to the
test period. Validation cohorts differed between the two experiments;
their scores should not be treated as a controlled before/after comparison.

## Interpretation

The retrieval stage improved, but retrieval is only a ceiling on ranking
quality. Sparse review-only feedback, the large catalog, a high cold-start
share, catalog availability, and changes between time periods constrain
the observed results. These are hypotheses to investigate, not a proven
causal attribution. A popularity baseline is a sensible conservative
choice in this development evaluation. The UI preserves all methods for
comparison; its selected ranker remains the validation winner.

The same test period was examined to diagnose and motivate the optimization
so it is now a development benchmark. Freeze the design before measuring on
a fresh independent holdout; do not claim an unbiased improvement on this
test set, or a live conversion uplift. The prior UCI retail and Amazon Digital
Music benchmark reports refer to earlier code versions.

## Reproduce using the local prepared data

```powershell
.\.venv\Scripts\python.exe -m recommenda train --data data/electronics-hf --artifacts artifacts/electronics-hf-optimized --factors 24 --candidate-k 250 --max-eval-users 500 --max-rank-users 1500 --lambdamart
.\.venv\Scripts\python.exe -m recommenda serve --artifacts artifacts/electronics-hf-optimized
```

Reports in the local artifact directories preserve full code and data
fingerprints. The versions above identify the author's measured runs, not
an assertion that later source changes yield byte-identical artifact IDs.
