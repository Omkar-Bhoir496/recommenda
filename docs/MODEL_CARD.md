# Model card — Recommenda 1.0

## Intended use
An educational, local-first e-commerce recommender for comparing top-K
retrieval and ranking techniques on historical interactions. It is designed for
offline experimentation and a local demo, not credit, health or other high-stakes
decisions and not an authenticated public shopping service.

## Inputs and outputs
- User profile ID, event history, item metadata and optional local likes/hides.
- Top-K eligible products with human-readable relevance-signal reasons.
- Offline quality, coverage, novelty and computation latency reports.
- Reasons are descriptive features, not causal explanations; scores are not
  calibrated probability estimates.

## Data
- **UCI Online Retail:** full official CC BY 4.0 workbook, credited to Daqing
  Chen (2015), DOI 10.24432/C5BW33. Complete purchase lines are transformed
  into implicit positive events; cancelled invoices, returns and unsuitable
  rows are excluded. First observed title and price form the catalog.
- **Amazon Reviews 2023:** official McAuley Lab Digital Music category,
  Hou et al. (2024), arXiv:2403.03952. Ratings >=4 are positives; lower
  ratings remain seen items. Metadata is a static snapshot.
- Synthetic fixture and 500-row UCI derivative are smoke tests only.
- Raw data, source user IDs and trained bundles are not committed to GitHub.
  UCI profile labels are pseudonymous. Do not treat pseudonymization as
  guaranteed anonymization; run a data protection review for production use.

## Training and selection
Sparse interaction confidence, item-to-history collaborative similarity,
TF-IDF and truncated SVD provide separate candidate rankings. Candidate union
and category affinity feed validation-selected weighted hybrid, a linear
pairwise ranker, a gradient-boosted comparator, and optional LightGBM
LambdaMART. Split on global time boundaries. Sample eligible warm validation
users before capping model training compute; hold out separate validation
user groups, choose by NDCG@K, refit selected learned ranker on all such
validation groups. The test labels are untouched by model fitting and selection.

Historical observed-catalog policy excludes first-observed future products.
The availability proxy is conservative and cannot replace a timestamped
catalog snapshot. The report records eligible and unavailable targets.
The Amazon metadata snapshot may contain descriptions revised after a
historical cutoff, so this limitation must be considered.

## Evaluation and reporting
See [UCI result](uci-retail-benchmark.json) and
[Amazon Digital Music result](amazon-digital-music-benchmark.json), with
initial-run reports preserved to show the development history. Results are
offline and sample/cutoff-specific; no live A/B test or conversion lift was
measured. Both sources have selection and missing-exposure bias. Amazon
Digital Music has an exceptionally sparse user–item matrix, limited positive
history for most test shoppers and many products first observed after the
cutoff. Cold-start recommendations are intentionally popularity-based;
content features become useful once a profile has a positive interaction.

## Reliability and limitations
Exact catalog scoring is intended for bounded catalogs. In-process cache and
telemetry reset on restart. SQLite stores local user preferences, not a
distributed events pipeline. No authentication or authorization is implemented
for shared public use; keep the server bound to loopback or use an appropriately
secured environment. Joblib bundles must be trusted. No paid infrastructure
is required to run the demo or local benchmark after installing packages.

## Reproducibility
CLI config, source and data fingerprints, source-code fingerprint, seed,
catalog policy, ranker selection record, and artifact run version are captured.
The release workflow verifies real-data benchmark, actual browser interaction
and container startup. Re-run on the target hardware and with the intended
catalog before making new performance claims.
