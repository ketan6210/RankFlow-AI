# Evaluation methodology

RankFlow uses two intentionally separate evaluation regimes.

## Official MIND impression ranking

This track requires `data/raw/MINDsmall_dev/behaviors.tsv`. For every validation impression, the model scores only the articles Microsoft included in that impression. Candidate grouping is preserved and AUC, MRR, NDCG@5, and NDCG@10 are macro-averaged over valid impressions. Cold, medium, and warm cohorts use the history attached to each impression.

This track is benchmark-compatible in task structure. It must not be reported until the official dev archive is available and the pipeline has been rerun with `evaluation_mode=official_mind`.

## Chronological full-catalog recommendation

This track retrieves 200 candidates from the complete article index for each eligible held-out user, then applies the production ranker. It reports Recall@50/100/200, candidate miss rate, p50/p95/p99 retrieval latency, NDCG, MAP, and Hit Rate. It also reports all primary metrics for:

- cold users: fewer than 5 history clicks;
- medium users: 5–19 history clicks;
- warm users: at least 20 history clicks.

The current 2,000-user run has candidate miss rate 0.941, showing that candidate generation remains the dominant bottleneck.

## Why the numbers differ

Official impression ranking chooses among a small exposed candidate set. Full-catalog recommendation must first find relevant items among every indexed article. The latter contains a retrieval failure mode that the benchmark task does not measure. NDCG values from these regimes are therefore not directly comparable.

## Data availability

On August 20, 2026, Microsoft’s documented MIND-small blob returned HTTP 409 `PublicAccessNotPermitted`. RankFlow does not substitute an unverified mirror or fabricate official benchmark metrics. The official evaluator and tests are ready to run when a licensed dev archive is supplied.
