# Phase 2 evaluation report

## Setup

Metrics were computed on 2,000 deterministic eligible users from the held-out final 20% of complete MIND-small impressions. This is a chronological split, not a random split. Retrieval considers all 51,282 articles and returns 200 candidates.

## Results

| Metric | Result |
|---|---:|
| Recall@50 / @100 / @200 | 0.0084 / 0.0182 / 0.0303 |
| Retrieval-only NDCG@10 | 0.0016 |
| Logistic ranker NDCG@10 | **0.0095** |
| GBDT ranker NDCG@10 | 0.0067 |
| Popularity NDCG@10 | 0.0005 |
| GBDT MAP@10 / Hit Rate@10 | 0.0048 / 0.0160 |
| Retrieval latency p50 / p99 | 0.25 ms / 0.30 ms |
| Cold / warm GBDT NDCG@10 | 0.0040 / 0.0071 |

The GBDT improves NDCG@10 by 308.7% over retrieval-only ordering. Two-tower retrieval ordering improves NDCG@10 by 219.3% over popularity, although popularity has better Recall@200 (0.0421 versus 0.0303). This distinction matters: popular stories cover more clicks at a wide cutoff, while personalization puts relevant stories earlier.

## Ablations and model comparison

The Phase 1 logistic ranker is strongest on listwise NDCG@10 in this experiment. On 60,000 held-out impression rows, LightGBM has lower pointwise log loss than the two-layer neural ranker (0.5352 versus 0.5687). The mismatch shows why optimizing pointwise click loss alone does not guarantee the best top-k order.

Native LightGBM and PyTorch both use OpenMP on macOS. They are trained in one process, but recommendation-list evaluation uses the saved portable GBDT equivalent to avoid loading conflicting OpenMP runtimes beside FAISS. The selected backend is recorded in `artifacts/evaluation.json`.

## Cold start and errors

Warm-user NDCG@10 is 0.0071 versus 0.0040 for users with fewer than five history clicks, a 44.6% degradation. All 15 manually captured bad examples were candidate misses: the clicked article never entered the 200-item candidate set. The next iteration should therefore improve retrieval before adding ranker complexity—hard negatives, a pretrained text encoder, and a larger training set are higher-value changes than a deeper ranker.

Raw examples with clicked and recommended titles are in `artifacts/error_analysis.json`.
