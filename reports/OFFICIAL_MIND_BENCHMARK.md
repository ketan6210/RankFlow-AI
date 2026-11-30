# Official MIND-small benchmark

## Evaluation protocol

The model was trained on `MINDsmall_train` and evaluated on candidates grouped within each `MINDsmall_dev` impression. Metrics are macro-averaged over valid impressions. This is distinct from full-catalog recommendation, where the model must first find relevant articles from the entire catalog.

## Official impression-ranking results

| Model | AUC | MRR | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| Shared-token two-tower + logistic ranker | 0.5803 | 0.3057 | 0.2888 | 0.3490 |

The evaluation contains 70,938 valid impressions. A further 2,214 impressions were skipped because the current learned user/catalog artifacts could not produce a valid scored group. This coverage limitation is reported rather than silently removed.

## History cohorts

| Cohort | Impressions | AUC | MRR | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Cold: fewer than 5 clicks | 8,092 | 0.5783 | 0.3316 | 0.3317 | 0.3905 |
| Medium: 5–19 clicks | 27,060 | 0.5909 | 0.3193 | 0.3111 | 0.3700 |
| Warm: at least 20 clicks | 35,786 | 0.5728 | 0.2896 | 0.2623 | 0.3238 |

The stronger cold-cohort impression NDCG does not mean cold-start is solved. Official impressions differ in candidate composition and difficulty across cohorts. Full-catalog candidate miss rate remains the more direct retrieval diagnostic.

## Full-catalog results on official dev period

| Recall@50 | Recall@100 | Recall@200 | Candidate miss rate | NDCG@10 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0043 | 0.0072 | 0.0123 | 0.9755 | 0.0057 | 0.40 ms | 0.50 ms |

These values must not be compared numerically with the official impression-ranking table. The full-catalog track is considerably harder because it includes candidate-generation failures.
