# Retrieval encoder ablation

## Research question

Does a frozen pretrained sentence encoder improve full-catalog candidate retrieval enough to justify its larger vectors and higher exact-search latency?

All models are evaluated on the same deterministic 2,000-user sample from official `MINDsmall_dev`. The catalog contains 65,238 articles. Downstream NDCG uses the existing logistic ranker, so this experiment isolates the effect of candidate representation as closely as practical.

## Results

| Model | Hard negatives | Fine-tuned | Recall@50 | Recall@100 | Recall@200 | Miss rate | NDCG@10 | p99 exact search | Artifact size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 token mean | No | Task-trained | 0.0043 | 0.0072 | 0.0123 | 0.9755 | 0.00574 | 0.34 ms | 37.9 MB |
| v2 token + hard negatives | Yes | Task-trained | 0.0071 | 0.0101 | 0.0177 | 0.9665 | 0.00693 | 0.39 ms | 38.0 MB |
| v3 frozen MiniLM | No | No | **0.0122** | **0.0224** | **0.0384** | **0.9310** | **0.01316** | 2.21 ms | 224.3 MB |

Hard negatives improve the token model's Recall@200 by 44.6% and downstream NDCG@10 by 20.9%. Frozen MiniLM improves Recall@200 by 212.6% and downstream NDCG@10 by 129.3% relative to v1.

## Offline cost

`all-MiniLM-L6-v2` has approximately 90.9 MB of parameters and produces 384-dimensional vectors. On the local Apple environment it encoded 65,238 articles in 85.6 seconds and generated 91,935 user vectors in 0.87 seconds. The compressed embedding artifact is 224.3 MB, versus approximately 38 MB for the 64-dimensional token models.

The FAISS structure used here is `IndexFlatIP`, which is exact exhaustive inner-product search—not ANN. MiniLM p99 is still only 2.21 ms at this catalog size, but its higher dimensionality makes the next HNSW/IVF experiment important.

## Decision

Promote frozen MiniLM as the best current research retriever. It provides a large quality gain for a small absolute latency increase at 65k articles. Do not yet promote it blindly as the production default: the ranker was calibrated on token-retrieval scores, model artifact distribution needs deployment planning, and V4/V5 hard-negative/fine-tuning experiments remain outstanding.

## Limitations

- Results measure full-catalog retrieval, not official impression ranking.
- User vectors are mean-pooled pretrained article vectors; sequence order is not modeled.
- MiniLM is frozen and has not learned MIND-specific click semantics.
- The existing downstream ranker is not recalibrated for each encoder.
- Timing is hardware-specific and excludes remote network serving.
