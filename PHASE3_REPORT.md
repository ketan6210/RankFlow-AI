# Phase 3 production report

## Serving benchmark

The benchmark issued 1,000 in-process requests at concurrency 20 across 100 users. The in-memory LRU reached an 87.8% hit rate.

| Statistic | Result |
|---|---:|
| p50 | <0.01 ms (cache hit) |
| p95 | 9.11 ms |
| p99 | 41.24 ms |
| Approximate throughput | 11,311 requests/s |

These are model-serving measurements without network overhead, not claims about deployed HTTP performance. Raw results are in `artifacts/benchmark.json`.

## Offline A/B replay

Hypothesis: the Phase 2 GBDT improves NDCG@10 over the Phase 1 logistic ranker.

| Variant | NDCG@10 | CTR proxy (Hit Rate@10) |
|---|---:|---:|
| Control: logistic | **0.00947** | **0.0285** |
| Treatment: GBDT | 0.00666 | 0.0160 |

The treatment produced a -29.7% NDCG change. Decision: **keep control**. Pointwise LightGBM log loss was better, but the offline replay shows that it does not translate to top-k quality. Raw results are in `artifacts/ab_simulation.json`.

## Feature freshness and drift

Batch features are article popularity and recency. The lightweight real-time layer accepts the last three session clicks, using them to update category affinity and explanations. Simulated live candidate traffic triggered drift on retrieval score, recency, and popularity; category match remained within the 0.5 standardized-mean threshold. In production, this alert should trigger investigation and retraining—not an automatic rollout.

## Deployment

The Docker image includes a health check and Linux OpenMP runtime. `deploy/cloudrun.yaml` defines Cloud Run resources, concurrency, autoscaling, and startup probing. Actual deployment requires a Google Cloud project, Artifact Registry location, credentials, and billing authorization and was therefore not performed automatically.
