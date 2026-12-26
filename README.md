# Recommenda

A local-first, two-stage recommendation system for e-commerce. Recommenda combines sparse interaction models and product descriptions, generates a union of candidates, and learns how to rank them from chronologically held-out preference pairs.

**Version 1.0 — local-first release.** Six retrieval/serving modes, validation-selected linear/boosted/optional LambdaMART ranking, persistent feedback, bounded serving cache, telemetry, repeatable experiments, and an automated full-data/browser/container verification workflow. The real UCI retail benchmark is now verified; the synthetic and 500-row smoke reports are separately labelled. No paid API, GPU, or cloud subscription is required.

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

- **Discover:** compare six approaches, obtain ranked recommendations, inspect product details, and try historical or new-shopper profiles. The responsive dashboard has a persistent light/dark theme, data-driven summary cards and preference controls.
- **Catalog:** search and filter products, like or hide products to update the current user's preferences.
- **Model lab:** compare offline ranking metrics, catalog coverage, candidate recall, warm/cold shopper segments, split sizes, ranker-versus-popularity outcome and inference latency.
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
| Ingestion | Amazon Reviews 2023 JSONL, JSONL.GZ and optional resumable Hugging Face Parquet streaming, deterministic whole-user sampling |
| Popularity | Log-transformed count of positive interactions |
| Collaborative | Sparse normalized user vectors for item-to-profile similarity |
| Content | TF-IDF unigram/bigram cosine similarity across titles, categories, descriptions |
| Latent factors | Truncated SVD on weighted sparse user-item interaction matrix, item-factor profile similarity |
| Hybrid retrieval | Union of four retrievers plus popularity-weighted category and content candidates, popularity tie-breaking |
| Ranker | Validation-selected popularity baseline, weighted hybrid, pairwise logistic regression, gradient boosting, optional LightGBM LambdaMART, and popularity-prior blends |
| Cold start | Popularity backfill for users with no positive history; content for metadata-only items |
| Inference | FastAPI, feedback-aware bounded LRU cache, SQLite preferences, aggregate latency and cache telemetry |
| MLOps | Reproducible seed, data fingerprints, versioned model + JSON report, atomic latest pointer |
| Quality checks | 26 local unit/integration tests, CI, separate browser/container/full-data verification |
| Packaging | Python package, Dockerfile and Compose configuration |

## Stream Amazon Electronics without downloading the raw archives

The [official Hugging Face dataset mirror](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) stores reviews and metadata in Parquet shards. The optional streaming adapter uses range requests and reads only the necessary columns, saving sampled interactions and matching product metadata locally. It does not intentionally download or retain full raw archives. Python 3.11/3.12 and a CPU are sufficient; actual network transfer, time and memory depend on the data and connection.

In PowerShell, from the repository root (create the virtual environment only if needed):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[hf,rank]"
.\.venv\Scripts\python.exe -m recommenda ingest-hf --category Electronics --review-shards 2 --user-fraction 0.02 --data data/electronics-hf-pilot
.\.venv\Scripts\python.exe -m recommenda train --data data/electronics-hf-pilot --artifacts artifacts/electronics-hf-pilot --factors 24 --candidate-k 80 --max-eval-users 500 --max-rank-users 500 --lambdamart
.\.venv\Scripts\python.exe -m recommenda serve --artifacts artifacts/electronics-hf-pilot
```

Open http://127.0.0.1:8000. The pilot scans two seed-selected review shards and retains approximately 2% of their users. All matching catalog titles, categories and prices are retained; lean mode omits image URLs and long descriptions to reduce transfer. Metadata shards still need scanning. Running the same ingestion command again resumes completed shards (for an unchanged source revision and options). If the current main revision lacks review Parquet shards, the adapter checks a known official historical Parquet snapshot with matching review and metadata files. Explicit revisions are never silently changed. Pin the full revision SHA printed by the command with `--revision SHA` if necessary. This pilot may miss parts of user histories and is not a full-category benchmark.

After the pilot works, run a more defensible whole-category user sample:

```powershell
.\.venv\Scripts\python.exe -m recommenda ingest-hf --category Electronics --user-fraction 0.003 --data data/electronics-hf
.\.venv\Scripts\python.exe -m recommenda train --data data/electronics-hf --artifacts artifacts/electronics-hf --factors 24 --candidate-k 80 --max-eval-users 500 --max-rank-users 500 --lambdamart
.\.venv\Scripts\python.exe -m recommenda serve --artifacts artifacts/electronics-hf
```

This scans all review shards while retaining about 0.3% of users (not exactly 0.3% of interactions). It can take substantially longer, but retains each sampled user's in-category history. Use `--metadata-mode rich` if descriptions/features and images are needed; this increases transfer. All normal ranking algorithms are unchanged. Use a matching category name for another Amazon category and a new output directory. Provenance, scope, matched item count and selected shards are recorded in `source.json`; checkpoint data stays in the ignored `data/` directory.

### Electronics retrieval and validation optimization

The original local Electronics whole-category sample (132,965 sampled interactions
before cleansing and 71,417 matching products) showed 8.41% candidate recall,
57.4% cold-start users among 500 evaluated users, and lower NDCG@10 for the
learned ranker than popularity (0.010523 vs 0.013125). These are the user's
reported baseline results, not an independently rerun benchmark of the updated code. [Actual development benchmark results](docs/electronics-benchmark.md) record both experiments: candidate recall improved from 8.41% to 14.83% (+76.2% relative), whereas selected-ranker NDCG@10 declined from 0.010523 to 0.008040. Popularity remained the stronger held-out baseline. These results are transparently reported rather than presented as ranking improvements.

The updated engine retrieves popular products in relevant categories and
popularity-weighted content matches, breaks score ties with popularity, and
compares the popularity baseline and 50%/80% popularity-prior blends with the
original rankers using held-out validation query groups. It retains the simpler
baseline when it wins or ties. No additional dataset download is needed.

To test the update without overwriting the original benchmark (PowerShell):

```powershell
git pull origin main
.\.venv\Scripts\python.exe -m recommenda train --data data/electronics-hf --artifacts artifacts/electronics-hf-optimized --factors 24 --candidate-k 250 --max-eval-users 500 --max-rank-users 1500 --lambdamart
```

The larger candidate and validation query caps are experimental choices,
not guaranteed improvements. Compare candidate recall, warm-user NDCG,
coverage and latency against the previous run. The same test set has already
been inspected and should now be treated as a development benchmark; a fresh
temporal holdout or independently sampled users are needed for a final
unbiased performance claim.

## Train on real Amazon Reviews 2023 data

Source: [McAuley Lab official dataset page](https://amazon-reviews-2023.github.io/). Download matching `review` and `meta` JSONL.GZ files from the same category. The planned target is **Electronics**, but it has tens of millions of reviews; begin with a small sample or a smaller category for laptop iteration. The data provider's terms govern use and redistribution. Raw datasets and trained artifacts are excluded from Git.

Example PowerShell commands (adjust filenames to your downloaded files):

```powershell
python -m recommenda ingest-amazon --reviews data/Electronics.jsonl.gz --metadata data/meta_Electronics.jsonl.gz --data data/amazon --user-fraction 0.01 --max-events 50000
python -m recommenda train --data data/amazon --artifacts artifacts/amazon --factors 32 --candidate-k 100 --max-eval-users 500 --max-rank-users 1000
python -m recommenda serve --artifacts artifacts/amazon
```

A hard event cap stops the file scan early: this can bias the sample by file ordering. For a more defensible benchmark, remove `--max-events` and lower the user fraction as needed; it scans the whole review file and retains sampled users' histories. Metadata loading scans the file and keeps matching product IDs. Adjust based on measured memory and runtime. An overly sparse sample may not yield enough validation pairs; the selector explicitly retains the popularity baseline if the validation evidence is insufficient.

For an automated real Amazon benchmark with a smaller full category:

```powershell
python -m pip install -e ".[rank]"
python scripts/amazon_benchmark.py --category Digital_Music --lambdamart
python -m recommenda serve --artifacts data/amazon-release/artifacts
```

The script records both official compressed-file hashes, category and sampling settings, then exports only aggregate metrics. Digital Music is a tractable Amazon category, **not Electronics**; review data is often sparse and a high cold-start share is expected. Electronics is also supported but its full raw download and training footprint are much larger. The separate Amazon benchmark workflow runs only automatically on public repositories when its workflow file or ranking implementation changes.

### Verified Amazon Digital Music results (pre-optimization release)

[Final measured report](docs/amazon-digital-music-benchmark.json) · [Amazon benchmark workflow](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851356)

| Dataset / evaluation | Value |
|---|---:|
| Unique review interactions | 128,763 |
| Users / catalog items | 100,952 / 70,511 |
| Evaluated eligible test users | 800 |
| Cold-start / warm test users | 730 / 70 |
| Target catalog coverage | 29.84% |
| Candidate recall | 6.25% |
| p95 all-method computation latency | 42.43 ms |

| Method | NDCG@10 | Recall@10 |
|---|---:|---:|
| Popularity | 0.003223 | 0.005000 |
| Collaborative | 0.003647 | 0.005250 |
| Content | 0.004566 | 0.008750 |
| SVD | 0.003978 | 0.007500 |
| Hybrid | 0.003599 | 0.006250 |
| Validation-selected boosted ranker | 0.004602 | 0.007750 |

This is a challenging sparse cold-start benchmark, not a high absolute-quality
result. The paired NDCG-difference interval [0.000000, 0.003182] includes zero.
Most users have no positive history and many test products were not
historically observable. The corrected sampler trained on 467 eligible
validation queries (vs 21 in the [initial run](docs/amazon-digital-music-initial.json)).
The full results are preserved, including warm/cold breakdown and uncertainty,
rather than presenting relative gains alone.

Normalized `events.csv`: `user_id,item_id,rating,timestamp` (Unix seconds).
Normalized `items.csv`: `item_id,title,category,description,price,image_url`.
A custom dataset with these columns also works with `train --data <directory>`.

Amazon citation: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024, [arXiv:2403.03952](https://arxiv.org/abs/2403.03952).

## Evaluation protocol

1. Validate schemas, deduplicate user/item pairs using the first chronological event, and normalize timestamps.
2. Split globally into train, validation and test by unique timestamp quantiles, without splitting tied timestamps. Actual event proportions may differ. By default, each retriever sees only catalog items observed before its cutoff; `--catalog-policy static` is an explicit alternative when a timestamped catalog is known.
3. Treat ratings at least 4 as positive implicit interactions; low-rated items remain in seen history. Missing interaction ≠ dislike.
4. Fit retrieval on train only. Build candidate query groups from validation history, train on 75% of those groups, compare popularity, weighted hybrid, pairwise and gradient-boosted ranking (optionally LambdaMART), plus popularity-prior blends, on the other 25%, and select by NDCG@K. Refit the selected learned ranker on all available validation groups. Do not inject held-out positives into the candidate pool.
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

### Verified UCI results (official workbook)

[Full measured report](docs/uci-retail-benchmark.json) · [GitHub release verification run](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851276)

| Dataset / evaluation | Value |
|---|---:|
| Raw workbook transaction rows | 541,909 |
| Valid purchase rows before deduplication | 396,337 |
| Unique positive user–product interactions | 266,221 |
| Customers / catalog products | 4,334 / 3,659 |
| Evaluated held-out test users | 1,500 (of 1,973 eligible) |
| Serving catalog target coverage | 97.74% |
| Candidate recall | 31.47% |
| p95 computation latency (all six methods) | 5.24 ms |

| Model | NDCG@10 | Recall@10 | Precision@10 |
|---|---:|---:|---:|
| Popularity | 0.047388 | 0.021891 | 0.042000 |
| Collaborative | 0.077212 | 0.042560 | 0.064067 |
| Content-based | 0.072863 | 0.042299 | 0.060067 |
| SVD | 0.053583 | 0.028515 | 0.046200 |
| Weighted hybrid | 0.085282 | 0.046987 | 0.070933 |
| **Validation-selected LambdaMART ranker** | **0.082494** | **0.044808** | **0.070267** |

The ranker was selected on validation NDCG, not on the test table, and improved offline NDCG@10 by **74.1% relative to the popularity baseline** (absolute +0.03511; paired bootstrap 95% interval [0.02849, 0.04187]). The fixed weighted hybrid happened to score higher on test (0.085282); it was not promoted using test labels. The earlier [initial UCI run](docs/uci-retail-initial.json) selected boosted ranking and measured 0.087348 NDCG@10. The final version samples eligible warm validation users *before* its training cap, so its validation-based selection is more defensible. Candidate recall and low absolute recall expose room for further retrieval improvement; this is not a claim of live conversion or production-scale performance. The latency measures all ranking orders in the offline run, not network latency or an infrastructure SLA.

### Verified application screenshots

The actual Chromium smoke run exercised guest recommendations, persistent preference feedback, product search, model lab, and mobile layout. These screenshots use the explicitly labelled **synthetic UI fixture**, not the real UCI metrics.

![Desktop Model Lab](docs/screenshots/model-lab-desktop.png)

[Mobile screenshot](docs/screenshots/model-lab-mobile.png)

The GitHub **Release verification** workflow runs the full UCI benchmark, Playwright browser smoke and Docker smoke on public repositories when its workflow file or ranking implementation changes. For private repositories, it runs only on explicit manual dispatch; check the included Actions allowance before running if you want to avoid charges. The workflow uploads only aggregate data and UI screenshots, never raw purchase/customer data or trained bundles.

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

Docker and real-browser smoke checks both passed in the [release verification workflow](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851276). All 21 local model/API tests and the Python 3.11/3.12 CI workflow passed. The local notebook/shell environment does not contain Docker or Chromium, so those checks were performed on the GitHub runner. The frontend is served by FastAPI; no Node build requirement.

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


## Release and placement documentation

- [Model card](docs/MODEL_CARD.md) — intended use, source provenance, evaluation and limitations.
- [Resume and interview guide](docs/RESUME.md) — verified bullet points, technical interview notes and demonstration sequence.
- [Design notes](docs/DESIGN.md) — retrieval math, ranking, leakage controls and system scaling.

The release code was verified by passing [Python CI](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851160),
[real UCI + browser + Docker](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851276)
and [real Amazon](https://github.com/Omkar-Bhoir496/recommenda/actions/runs/51913851356) workflows.
The two full benchmark reports, two initial benchmark reports, smoke reports and
actual browser screenshots are committed. Raw datasets and model artifacts are
not redistributed.
