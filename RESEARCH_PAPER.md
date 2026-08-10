# RankFlow AI: Two-Stage Personalized News Recommendation Under Retrieval Constraints

## Abstract

RankFlow AI is a two-stage news recommender evaluated on 5.84 million MIND-small impressions from 50,000 anonymized users. A shared-space neural two-tower retrieves candidates and a feature ranker orders the final feed. On 2,000 chronologically held-out users, hard-negative mining improves Recall@200 from 0.0303 to 0.0378 and downstream NDCG@10 from 0.00947 to 0.01167. Bootstrap and paired randomization analysis shows that the logistic ranker significantly outperforms the GBDT treatment despite worse pointwise model complexity assumptions. A diversity re-ranker increases category coverage by 48.5% at a 2.8% NDCG cost. The results demonstrate that retrieval quality, ranking loss alignment, and multi-objective product constraints matter more than model complexity alone.

## 1. Problem

Given a user click history and a catalog of 51,282 news articles, retrieve 200 plausible candidates and rank ten articles for likely relevance. The system must remain measurable and locally serveable while exposing production concerns such as latency, caching, drift, model versioning, and rollback.

## 2. Method

The data is divided by complete impression timestamp: the earliest 80% is training data and the latest 20% is held out. The two-tower model encodes clicked article content for users and title, abstract, category, and subcategory content for candidates. It uses shared token embeddings, mean pooling, normalization, in-batch negatives, and contrastive cross-entropy. FAISS performs inner-product retrieval.

The ranker uses retrieval score, article recency, category affinity, and log popularity. Logistic, LightGBM, portable GBDT, and two-layer neural models are compared. Final feeds are evaluated with Recall, NDCG, MAP, and Hit Rate rather than classification loss alone.

Retrieval v2 mines high-scoring unclicked candidates with the v1 model and adds a margin-based hard-negative objective. Multi-objective inference greedily balances click score against unseen-category coverage.

## 3. Experiments

All primary ranking estimates use the same deterministic set of 2,000 eligible held-out users. Uncertainty uses 5,000 user-level bootstrap resamples. Ranker differences use a paired randomization test with 10,000 sign permutations. Robustness is checked with ten seeded 80% user replays.

| Retrieval version | Recall@200 | Downstream logistic NDCG@10 |
|---|---:|---:|
| v1: in-batch negatives | 0.03028 | 0.00947 |
| v2: + hard negatives | **0.03781** | **0.01167** |

| Ranking method | NDCG@10 | 95% bootstrap CI |
|---|---:|---:|
| Retrieval ordering | 0.00163 | [0.00041, 0.00332] |
| Logistic | **0.00947** | **[0.00672, 0.01258]** |
| GBDT | 0.00666 | [0.00419, 0.00947] |

The paired logistic-minus-GBDT difference is 0.00281, with a 95% bootstrap interval of [0.00086, 0.00488] and paired randomization p=0.0046. Across ten replay seeds, GBDT lift is -30.0% ± 3.53%.

| Diversity weight | NDCG change | Category-coverage change |
|---|---:|---:|
| 0.05 | -1.72% | +10.85% |
| 0.10 | -3.00% | +22.42% |
| 0.20 | -2.79% | **+48.53%** |
| 0.40 | -19.74% | +118.68% |

Weight 0.20 is selected under the declared constraint of maximizing coverage with no more than 3% NDCG degradation.

## 4. Discussion

Hard negatives improve both candidate recall and downstream ranking, confirming retrieval as the dominant bottleneck. LightGBM has better pointwise validation log loss than the neural ranker, yet the simpler logistic ranker wins on list quality. The A/B replay therefore keeps logistic as control. This is a concrete example of training-objective and product-metric mismatch.

The diversity frontier shows why feeds cannot optimize clicks alone. A small relevance concession produces a large coverage gain, but aggressive diversity rapidly damages relevance. The correct weight is a product policy decision, not a universally optimal model constant.

## 5. Limitations

- MIND-small covers a short news window and cannot establish long-term preference quality.
- The available download lacked the official dev archive, so this study uses a chronological 80/20 impression split.
- Reader histories and clicks are implicit feedback; non-clicks do not necessarily mean dislike.
- NDCG values are low in absolute terms, and Recall@200 remains below a global popularity baseline.
- The custom token encoder is weaker than a modern pretrained language model.
- Simulated replay cannot replace randomized online experimentation.
- Local latency excludes public-network and managed-platform overhead.
- No claims about real-user CTR are made because human traffic has not yet been collected.

## 6. Future work

Use pretrained sentence encoders, impression-aware hard negatives, temporal user encoders, calibrated multi-task dwell prediction, and a real randomized user study. Deployment should add authenticated model administration, persistent feature storage, and a streaming event pipeline once traffic justifies that complexity.
