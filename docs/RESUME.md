# Recommenda — resume and interview guide

## Project description

**Recommenda | End-to-End E-commerce Recommendation and Ranking Engine**

Python, Pandas, NumPy, SciPy, Scikit-learn, optional LightGBM, FastAPI, SQLite,
HTML/CSS/JavaScript, Docker, GitHub Actions.

Suggested resume bullets (measured, not invented):

- Built a two-stage personalized recommendation pipeline combining sparse
  collaborative filtering, TF-IDF content retrieval, SVD and validation-selected
  ranking, with explicit cold-start handling and persistent user feedback.
- Processed **541,909 real UCI Online Retail transaction rows** into **266,221
  unique positive customer-product interactions**; evaluated **1,500** held-out
  test users and improved **NDCG@10 by 74.1% relative to popularity** (0.04739
  to 0.08249) with the validation-selected LightGBM LambdaMART ranker.
- Served recommendations through FastAPI with feedback-aware caching and
  aggregate inference telemetry; delivered a responsive front end, reproducible
  container setup, artifact versioning and **21 automated unit/integration
  tests**, plus successful GitHub browser and Docker smoke checks.

The main real benchmark is UCI Online Retail. A separate official Amazon Digital Music review benchmark contains 128,763 unique interactions and 70,511 products, with severe cold start and low absolute NDCG. Neither is Amazon Electronics.
The relative improvement is against a popularity baseline, not a commercial
system, and no conversion or revenue gain was measured.

## Evidence

- [Verified full UCI report](uci-retail-benchmark.json)
- [Verified official Amazon Digital Music report](amazon-digital-music-benchmark.json)
- [Release verification workflow](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851276)
- [Technical design](DESIGN.md)
- [Run instructions](../README.md)

## Interview preparation

1. **What problem does it solve?** Given historical purchase/review events and
   an item catalog, retrieve unseen eligible items, rank their predicted
   relevance, and adapt the profile to feedback.
2. **Why two stages?** Candidate retrieval reduces what ranking must score;
   ranking combines heterogeneous features. Candidate recall sets the ceiling
   of ranking quality and is explicitly measured.
3. **How is feedback represented?** Purchase events become positive binary
   implicit signals; review ratings >=4 are considered positive. Unobserved
   events are not known dislikes. Likes/hides change the live profile without
   pretending to retrain the offline model.
4. **Why use a global time split?** Random splits can expose future information.
   Features fit on earlier data, rankers use validation query groups, and final
   measurement uses future test positives. Tied timestamps stay together.
5. **Why select LambdaMART?** Final UCI validation held-out NDCG was 0.098652
   for LambdaMART, 0.091807 for boosted, 0.091050 for pairwise and 0.090157 for
   weighted hybrid; the choice was frozen before test results. The fixed hybrid
   happened to score higher on the test set, so do not claim LambdaMART wins
   every comparison. Amazon Digital Music selected boosted on validation.
6. **What is cold start?** An unseen or no-positive-history user gets popular
   products until they provide positive interactions. New-item availability
   is distinct from a new user and is explicitly assessed via catalog coverage.
7. **How does collaborative filtering work?** A user's interacted item vectors
   are aggregated in sparse normalized user-space. Similar items score higher.
   TF-IDF captures descriptive text and SVD captures latent interaction factors.
8. **Why NDCG rather than accuracy?** Top-K ranking rewards relevant items near
   the top and normalizes by an ideal ranking. Accuracy on a sparse interaction
   matrix is misleading due to many unobserved user-item pairs.
9. **What are limits of the benchmark?** UCI contains historical completed
   purchases, not impression data. Strong relative lift from a simple baseline
   does not imply high absolute recall or production conversion. The candidate
   recall of 31.47% shows why retrieval improvement is an obvious next step.
10. **What does retrieval scale look like?** Exact catalog scoring is adequate
    for this ~3.6k-item UCI catalog. The next step for millions of products is
    ANN retrieval, explicit latency/load testing, and persistent external caching
    when justified.
11. **How is deployment reproducible?** The CLI writes immutable bundles with
    fingerprints and JSON reports, a pointer selects a complete artifact, and
    Docker packages runtime dependencies. CI checks the API, frontend browser
    and container startup.
12. **What would change for public service?** Authenticate profiles, enforce
    access control, rate-limit API requests, monitor system-level metrics,
    validate data privacy, and evaluate against exposure-aware logs. The
    released application is a local demonstration and should not be exposed
    publicly unchanged.

## Demonstration order (five minutes)

1. Start the local app with the real-data artifact if available.
2. Show guest popularity fallback, like a product, observe updated personalized
   recommendations, switch strategy and inspect explanation signals.
3. Open Model Lab; identify data provenance, time split, precision/recall/NDCG,
   candidate recall and relative improvement.
4. Explain how validation-based selection avoids choosing a winner on test data.
5. Show CI, Docker instructions and artifact provenance, then discuss limitations.
