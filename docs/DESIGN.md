# Engineering design and interview notes

## Problem definition
Given a user and a product catalog, rank products by relevance while excluding previously seen and explicitly hidden products. Historical explicit ratings are transformed into implicit positive events. This is a top-K retrieval problem, not rating regression.

## Retrieval math

Let R be a sparse user-item matrix whose positive entries have confidence 1 + (rating − threshold)/2.

- **Popularity:** log(1 + number of positive users for item), scaled by the maximum.
- **Collaborative:** normalize rows of R transpose (each item's user-interaction vector); sum the normalized rows associated with a user’s positive history and normalize the sum. A dot product scores candidate similarity to that aggregate. This avoids building a dense item-item matrix.
- **Content:** TF-IDF sparse embeddings of static product metadata. Cosine similarity between mean normalized history embeddings and candidate item embeddings.
- **Latent factors:** truncated SVD approximates R by UΣVᵀ. The normalized rows of V represent items. Score cosine similarity to the mean history vector. This is a latent retrieval baseline, not an ALS or BPR implementation.
- **Category affinity:** fraction of positive history that matches the item's category, useful for cold items.

Generate top C by each retriever. Union the four sets (at most 4C distinct candidates). The weighted hybrid uses fixed, documented coefficients; the learned ranker instead scores feature differences. Exclude seen items and explicitly hidden or liked products from eligibility. A new shopper without history uses popularity.

## Pairwise learning
For each validation user, obtain the candidates from the frozen training-history retriever. Among those candidates, let x+ be a held-out positive and x− a sampled item with no observed validation positive. Fit no-intercept logistic regression to (x+ − x−, 1) and its negation with label 0. At inference, score s(x) = wᵀx. Then s(x+) − s(x−) estimates ordering preference. Because differences within a user cancel user-constant features, history-size has no learned effect in this linear model. A nonlinear ranker with interactions could explicitly model user activity.

A negative sample here is *unobserved*, not a confirmed dislike. Real e-commerce models can use impressions, clicks, carts, purchases, dwell time and exposure corrections, but those signals are absent in the review dataset.

## Leakage controls
- Split on global time boundaries, not random rows; timestamp ties stay together.
- Generate validation features using only training-history interactions.
- Fit ranker only on validation targets. Refit interaction retrievers on train + validation, then evaluate on held-out test events.
- Do not include metadata aggregate review counts, average ratings, or user review text.
- Exclude already seen items from candidate generation and target sets.
- Metadata is a current static snapshot. It may contain revised descriptions and items introduced after earlier cutoffs. Future work should reconstruct historical item availability from timestamped catalog data, or report a stricter known-catalog experiment.
- The current ingestion catalog is restricted to products present in the ingested review sample. This conditions the item universe on the sample, including future reviews; it is not a contemporaneous full-market catalog.
- Tuning should be restricted to validation; do not select a model repeatedly on the test set.

## Metrics
Precision@K = relevant recommendations / K. Recall@K = relevant recommendations / total relevant held-out items. NDCG@K discounts hits at lower ranks and normalizes by the ideal ranked list. MAP@K averages per-user average precision truncated at K. Hit Rate@K is the fraction of users with at least one hit. Catalog coverage is the fraction of items recommended at least once. Candidate recall bounds the achievable recall of ranking inside the candidate union.

Latency in the offline report is the computation time for all model orders per evaluated user, not an HTTP latency SLA. The UI additionally measures the recommendation call inside the server. Report dataset size, host configuration, split, K and sample size alongside performance.

## Model serving and verification
The artifact directory contains versioned joblib bundles, JSON reports and a latest pointer. Only load locally generated/trusted artifacts: joblib uses pickle and loading untrusted files can execute code. The version combines data fingerprints, retrieval and ranker configuration, and sklearn version. SQLite feedback is parameterized and persistent locally. A like augments the positive history; hiding removes a liked signal from the profile and excludes an item. Clearing an action restores original history behavior. This feedback mechanism does not train the offline ranker.

## Next experiments
1. Compare validation-selected weighted hybrid coefficients with the learned ranker on a genuine Amazon sample. Preserve a final test set.
2. Try implicit ALS or BPR as an independent retrieval baseline. Compare quality and memory.
3. Add cold-item and long-tail analysis, category diversity, novelty and popularity-bias reporting.
4. Compare LightGBM LambdaMART with the linear pairwise ranker using validation queries grouped by user, never test labels.
5. Replace exact scans with an appropriately benchmarked approximate nearest-neighbor index for larger catalogs.
6. Add model registry comparison, time-based monitoring and authenticated deployment only when justified. No paid service is required for the current version.

## Resume bullet template — fill with genuine data only
Built an end-to-end two-stage e-commerce recommender integrating sparse collaborative filtering, TF-IDF, SVD, and a supervised pairwise ranker; evaluated chronological holdout performance using NDCG@10, Recall@10 and candidate recall; served personalized recommendations through FastAPI with persistent feedback and automated tests. Add real dataset size and measured improvements only after running the genuine-data benchmark.
