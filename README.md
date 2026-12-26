# Recommenda

A local-first, two-stage recommendation system for e-commerce. Recommenda combines sparse interaction models and product descriptions, generates a union of candidates, and learns how to rank them from chronologically held-out preference pairs.

**Status:** functional v0.1 prototype. The included benchmark is synthetic; real Amazon benchmark results must be generated before making any performance claims. No paid APIs, GPU or cloud subscription required.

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
| Ranker | Pairwise logistic regression over popularity, collaborative, content, latent and category signals |
| Cold start | Popularity backfill for users with no positive history; content for metadata-only items |
| Inference | FastAPI; local feedback via SQLite |
| MLOps | Reproducible seed, data fingerprints, versioned model + JSON report, atomic latest pointer |
| Quality checks | unittest integration tests and GitHub Actions configuration |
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

Normalized `events.csv`: `user_id,item_id,rating,timestamp` (Unix seconds).
Normalized `items.csv`: `item_id,title,category,description,price,image_url`.
A custom dataset with these columns also works with `train --data <directory>`.

Amazon citation: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024, [arXiv:2403.03952](https://arxiv.org/abs/2403.03952).

## Evaluation protocol

1. Validate schemas, deduplicate user/item pairs using the first chronological event, and normalize timestamps.
2. Split globally into train, validation and test by unique timestamp quantiles, without splitting tied timestamps. Actual event proportions may differ.
3. Treat ratings at least 4 as positive implicit interactions; low-rated items remain in seen history. Missing interaction ≠ dislike.
4. Fit retrieval on train only. Train the ranker using observed validation positives vs unobserved retrieved candidates, sampled reproducibly. Do not inject held-out positives into the candidate pool.
5. Refit retrievers on train + validation for serving. Ranker weights remain fixed. Evaluate on future test positive items not present in the history.
6. Measure **Precision@K, Recall@K, NDCG@K, MAP@K, Hit Rate@K, catalog coverage and candidate recall** over full eligible catalogs. Report cold/warm user segments, target catalog exclusions and p50/p95 time for computing all six model orders.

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
| Pairwise ranker | 0.2091 | 0.2643 |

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

Example body: `{"user_id":"guest-123","item_id":"P00000","action":"like"}`.

## Test and containerize

```bash
python -m unittest discover -s tests -v
docker compose build
docker compose run --rm app recommenda demo
docker compose up
```

Docker configuration is provided; container execution has not been verified in the development workspace. Local API and model tests were run successfully. The web assets are served by FastAPI; there is no Node build requirement.

## Important limitations and next milestones

- The application is designed for **local demonstrations**. Do not expose a user-id-based API publicly without authentication, authorization, rate limits and privacy controls.
- Exact catalog scans are appropriate for a bounded subset, not millions of products; benchmark scale before adopting a sparse/ANN index.
- Synthetic metrics are only functional checks. Real data ingestion, data-quality audit, benchmark and cold-item analysis are the next priority.
- Descriptive reason labels identify recommendation signals, not causal or SHAP explanations.
- Local feedback changes live preference profiles but does not automatically retrain the model; periodic training is an explicit operation.
- The candidate union retrieves a bounded number from each method, then the ranker orders that union. The ranker cannot recover items that were never retrieved.
- This version intentionally uses a transparent pairwise linear ranker instead of requiring LightGBM, and SQLite instead of an external database. These decisions keep the development stack free and reproducible. Compare LambdaMART and ANN retrieval as later experiments, not resume claims.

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
