# Recommenda

A local-first, two-stage recommendation system for e-commerce. Recommenda combines sparse interaction models and product descriptions, generates a union of candidates, and learns how to rank them from chronologically held-out preference pairs.

**Version 1.0 — local-first release.** Six retrieval/serving modes, validation-selected linear/boosted/optional LambdaMART ranking, persistent feedback, bounded serving cache, telemetry, repeatable experiments, and an automated full-data/browser/container verification workflow. The included synthetic and 500-row retail smoke reports are clearly scoped; publish full-data performance claims only when the genuine benchmark report is verified. No paid API, GPU, or cloud subscription is required.

## Quick start

Python 3.11 or 3.12 recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m recommenda demo
python -m recommenda serve
```

On macOS/Linux, activate with `source .venv/bin/activate`.

Open **http://127.0.0.1:8000**. The synthetic fixture is generated locally, trains in seconds on a suitable CPU, and requires no network access after package installation. Explore:

- **Discover:** compare six approaches, obtain ranked recommendations, and try historical or new-shopper profiles.
- **Catalog:** search and filter products, like or hide products to update the current user's preferences.
- **Model lab:** compare offline ranking metrics, catalog coverage, candidate recall, split sizes and inference latency.
- **API:** interactive OpenAPI docs at http://127.0.0.1:8000/docs.

## Architecture

```mermaid
flowchart TD
    A[Review events + static product metadata] --> B[Validation, canonicalization, deduplication]
    B --> C[Global chronological split]
    C --> D[Training history]
    D --> E[Popularity, sparse item CF, TF-IDF, SVD]
    E --> F[Candidate union]
    C --> G[Validation-period positives]
    F --> H[Pairwise logistic ranker]
    G --> H
    C --> I[Refit retrieval on train + validation]
    H --> I
    I --> J[Offline held-out test evaluation]
    I --> K[Versioned local artifacts]
    K --> L[FastAPI inference]
    M[SQLite preferences] <--> L
    L <--> N[Responsive browser UI]
```

| Component | Implementation |
|---|---|
| Ingestion | Amazon Reviews 2023 JSONL and JSONL.GZ, deterministic whole-user sampling |
| Popularity | Log-transformed count of positive interactions |
| Collaborative | Sparse normalized user vectors for item-to-profile similarity |
| Content | TF-IDF unigram/bigram cosine similarity across titles, categories, descriptions |
| Latent factors | Truncated SVD on weighted sparse user-item interaction matrix, item-factor profile similarity |
| Hybrid retrieval | Union of top candidates from four independent methods |
| Ranker | Validation-selected weighted hybrid, pairwise logistic regression, gradient-boosted comparator and optional LightGBM LambdaMART |
| Cold start | Popularity backfill for users with no positive history; content for metadata-only items |
| Inference | FastAPI, feedback-aware bounded LRU cache, SQLite preferences, aggregate latency and cache telemetry |
| MLOps | Reproducible seed, data fingerprints, versioned model + JSON report, atomic latest pointer |
| Quality checks | 20 local unit/integration tests, CI, separate browser/container/full-data verification |
| Packaging | Python package, Dockerfile and Compose configuration |

## Train on real Amazon Reviews 2023 data

Source: [McAuley Lab official dataset page](https://amazon-reviews-2023.github.io/). Download matching `review` and `meta` JSONL.GZ files from the same category. The planned target is **Electronics**, but it has tens of millions of reviews; begin with a small sample or a smaller category for laptop iteration. The data provider's terms govern use and redistribution. Raw datasets and trained artifacts are excluded from Git.

Example PowerShell commands (adjust filenames to your downloaded files):

```powershell
python -m recommenda ingest-amazon --reviews data/Electronics.jsonl.gz --metadata data/meta_Electronics.jsonl.gz --data data/amazon --user-fraction 0.01 --max-events 50000
python -m recommenda train --data data/amazon --artifacts artifacts/amazon --factors 32 --candidate-k 100 --max-eval-users 500 --max-rank-users 1000
python -m recommenda serve --artifacts artifacts/amazon
```

A hard event cap stops the file scan early: this can bias the sample by file ordering. For a more defensible benchmark, remove `--max-events` and lower the user fraction as needed; it scans the whole review file and retains sampled users' histories. Metadata loading scans the file and keeps matching product IDs. Adjust based on measured memory and runtime. An overly sparse sample may not yield enough validation pairs; the ranker then explicitly falls back to the weighted hybrid.

For an automated real Amazon benchmark with a smaller full category:

```powershell
python -m pip install -e ".[rank]"
python scripts/amazon_benchmark.py --category Digital_Music --lambdamart
python -m recommenda serve --artifacts data/amazon-release/artifacts
```

The script records both official compressed-file hashes, category and sampling settings, then exports only aggregate metrics. Digital Music is a tractable Amazon category, **not Electronics**; review data is often sparse and a high cold-start share is expected. Electronics is also supported but its full raw download and training footprint are much larger. The separate Amazon benchmark workflow runs only automatically on public repositories when its workflow file changes.

Normalized `events.csv`: `user_id,item_id,rating,timestamp` (Unix seconds).
Normalized `items.csv`: `item_id,title,category,description,price,image_url`.
A custom dataset with these columns also works with `train --data <directory>`.

Amazon citation: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024, [arXiv:2403.03952](https://arxiv.org/abs/2403.03952).

## Evaluation protocol

1. Validate schemas, deduplicate user/item pairs using the first chronological event, and normalize timestamps.
2. Split globally into train, validation and test by unique timestamp quantiles, without splitting tied timestamps. Actual event proportions may differ. By default, each retriever sees only catalog items observed before its cutoff; `--catalog-policy static` is an explicit alternative when a timestamped catalog is known.
3. Treat ratings at least 4 as positive implicit interactions; low-rated items remain in seen history. Missing interaction ≠ dislike.
4. Fit retrieval on train only. Build candidate query groups from validation history, train on 75% of those groups, compare weighted hybrid, pairwise and gradient-boosted ranking (optionally LambdaMART) on the other 25%, and select by NDCG@K. Refit the selected learned ranker on all available validation groups. Do not inject held-out positives into the candidate pool.
5. Refit retrievers on train + validation for test serving. The selection and ranker weights are frozen. Evaluate future test positives not present in history.
6. Measure **Precision@K, Recall@K, NDCG@K, MAP@K, Hit Rate@K, catalog coverage and candidate recall** over full eligible catalogs. Report cold/warm segments, target catalog coverage, recall including unavailable targets for evaluated users, novelty, category diversity, paired bootstrap NDCG change, and p50/p95 computation latency.

The product catalog is treated as a static snapshot; metadata availability at historical cutoffs cannot be verified. Ranker validation negatives are unobserved items, not confirmed dislikes. The chosen model is not a calibrated purchase-probability estimator. Offline quality is not evidence of live conversion lift. See [design notes](docs/DESIGN.md).

### Reproducible synthetic smoke benchmark

Run `python -m recommenda demo` with the default seed. The stored [demo benchmark](docs/demo-benchmark.json) is from a successful local run; timings vary with hardware. **These values are synthetic test results only.**

| Method | NDCG@10 | Recall@10 |
|---|---:|---:|
| Popularity | 0.0381 | 0.0506 |
| Collaborative | 0.1917 | 0.2460 |
| Content | 0.1407 | 0.2005 |
| Latent factors | 0.1360 | 0.1747 |
| Hybrid | 0.1691 | 0.2178 |
| Validation-selected ranker (hybrid) | 0.1691 | 0.2178 |

## Real purchase benchmark: UCI Online Retail

The [official dataset](https://archive.ics.uci.edu/dataset/352/online-retail) is a separate e-commerce source with more than half a million transaction rows. It is not Amazon Electronics. It contains repeated retail purchases and product descriptions. The adapter removes cancelled invoices, returns, non-merchandise codes, missing customer identifiers and invalid prices, derives positive implicit events, assigns synthetic local profile labels, and retains the first observed product description and price. The source license is CC BY 4.0 (Chen, D. (2015), Online Retail, UCI, DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33)).

For a complete reproducible benchmark:

```powershell
python -m pip install -e ".[retail,rank]"
python scripts/release_benchmark.py --lambdamart
python -m recommenda serve --artifacts data/uci-release/artifacts
```

This script downloads the official workbook (or accepts `--xlsx <path>`), refuses undersized input, records SHA-256 provenance, prepares data and trains/evaluates the system. It exports an aggregate JSON report. The default 1,500 evaluated users and 1,200 validation ranker-query users are reproducible caps; increase them if computing resources permit. A small [real-data ingestion smoke report](docs/retail-smoke-report.json) uses the first 500 transaction rows from a public derived sample. Only six users had eligible test targets; this is explicitly **not** a statistically credible model comparison.

The GitHub **Release verification** workflow runs the full UCI benchmark, Playwright browser smoke and Docker smoke on public repositories when its workflow file changes. For private repositories, it runs only on explicit manual dispatch; check the included Actions allowance before running if you want to avoid charges. The workflow uploads only aggregate data and UI screenshots, never raw purchase/customer data or trained bundles.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Model availability and version |
| `GET /api/overview` | Dataset and model summary |
| `GET /api/catalog?q=keyboard&limit=20` | Search, filter, paginate |
| `GET /api/recommendations/guest-123?k=10&method=ranked` | Ranked recommendations |
| `POST /api/feedback` | Like, hide, or clear an item |
| `GET /api/feedback/guest-123` | Current user preferences |
| `GET /api/benchmark` | Offline test report |
| `GET /api/monitoring` | Aggregate request counts, p50/p95 latency and bounded cache statistics |

Example body: `{"user_id":"guest-123","item_id":"P00000","action":"like"}`.

## Test and containerize

```bash
python -m unittest discover -s tests -v
docker compose build
docker compose run --rm app recommenda demo
docker compose up
```

Docker and real-browser execution are covered by the separate release verification workflow; the current local workspace cannot run Chromium or Docker. Check the Actions results for verified status. All 20 local model/API tests passed. The frontend is served by FastAPI; no Node build requirement.

## Important limitations and next milestones

- The application is designed for **local demonstrations**. The local cache (256 entries) keys recommendations by current feedback; monitoring is process-local and does not retain user identifiers. Do not expose a user-id-based API publicly without authentication, authorization, rate limits and privacy controls.
- Exact catalog scans are appropriate for a bounded subset, not millions of products; benchmark scale before adopting a sparse/ANN index.
- Synthetic and first-day retail smoke metrics are only functional checks. Use the official full UCI benchmark and/or a genuine Amazon dataset for meaningful performance evidence. Availability and cold item metrics are reported separately.
- Descriptive reason labels identify recommendation signals, not causal or SHAP explanations.
- Local feedback changes live preference profiles but does not automatically retrain the model; periodic training is an explicit operation.
- The candidate union retrieves a bounded number from each method, then the ranker orders that union. The ranker cannot recover items that were never retrieved.
- LightGBM is optional; the core can compare transparent pairwise and nonlinear gradient-boosted rankers without it. SQLite and an in-process cache keep the system free and self-contained. ANN retrieval, external model registries, distributed serving and authenticated cloud deployment remain scale-dependent extensions, not claims.

## Repository structure

```text
recommenda/
  recommenda/
    data.py       # ingestion and synthetic fixture
    split.py      # temporal split and relevance targets
    engine.py     # four retrievers, hybrid, ranker
    evaluate.py   # offline ranking metrics
    train.py      # training and artifact lifecycle
    feedback.py   # SQLite preference storage
    api.py        # endpoints
    cli.py        # CLI
    web/          # responsive app
  tests/
  docs/
  data/           # ignored except placeholder
  artifacts/      # ignored except placeholder
  .github/workflows/ci.yml
  Dockerfile
  compose.yaml
  pyproject.toml
```
