# RankFlow AI

A production-oriented two-stage personalized news recommender built on MIND-small. A neural two-tower model retrieves 200 content-relevant stories, then a click ranker uses retrieval score, recency, category affinity, and popularity to produce a top-10 feed.

## Phase 1 architecture

```text
MIND train/dev TSV → chronological CSV pipeline → two-tower embeddings → FAISS candidates
                                                                    ↓
Browser feed ← FastAPI /recommend ← logistic click ranker ← context features
```

```mermaid
flowchart LR
  M[MIND logs] --> P[Chronological pipeline]
  P --> T[Two-tower training]
  P --> R[Ranker training]
  T --> F[FAISS index]
  F --> API[FastAPI serving]
  R --> API
  FS[Batch + session features] --> API
  API --> C[In-memory LRU]
  API --> UI[Recommendation UI]
  API --> D[Evaluation dashboard]
  API --> MON[Prediction monitoring]
```

When both archives are present, the MIND official train set is used for model training and its later dev set is preserved as the time-based test split. If only `MINDsmall_train` is available, complete impressions are split 80/20 by timestamp. No random interaction split is used. The two-tower content encoders are `EmbeddingBag` towers trained with in-batch negatives; vectors are L2-normalized for inner-product retrieval.

## Run locally

Requires Python 3.11–3.13 and `uv` (recommended).

```bash
uv sync
./scripts/download_data.sh
uv run ./scripts/train_phase1.sh
uv run uvicorn src.serving.api:app --reload
```

Open <http://127.0.0.1:8000>. First training takes several minutes. For a quick smoke run use `EPOCHS=1 MAX_PAIRS=5000 uv run ./scripts/train_phase1.sh`.

### Interactive demo

The home page is a real feedback loop, not a static dataset-user selector:

1. A new anonymous browser visitor chooses interests such as sports, news, or finance.
2. RankFlow creates a UUID-only profile in local SQLite storage and builds a feed from the trained article embeddings and ranker.
3. Opening an article records an `ARTICLE_CLICK`; returning to the feed rebuilds recommendations and excludes articles already opened.
4. Searching records a `SEARCH` signal and immediately influences the next feed.
5. **Reset personalization** deletes the visitor's interests, searches, and clicks.

No account, name, or email is collected. The large list of MIND reader IDs remains available at <http://127.0.0.1:8000/ml-playground> for reproducible offline-model inspection; those IDs are historical anonymous dataset identifiers, not app accounts.

MIND contains historical article text and often has expired or inaccessible publisher URLs. For this reason, recommendation cards open a local article-detail page backed by the dataset instead of redirecting to dead external links.

The home feed also has a **Live readable news** mode backed by The Guardian Open Platform. It returns current headlines, images, attribution, and complete article text while the historical mode remains available for reproducible MIND evaluation. The documented `test` key works for development; for reliable personal use, register a free non-commercial developer key at <https://open-platform.theguardian.com/access/> and start the server with `GUARDIAN_API_KEY=your_key`.

API:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/articles/N55528
curl -X POST http://127.0.0.1:8000/recommend -H 'content-type: application/json' -d '{"user_id":"U13740"}'
```

## Docker

Train artifacts locally first (the app deliberately keeps training out of container startup), then:

```bash
docker build -t rankflow-ai .
docker run --rm -p 8000:8000 rankflow-ai
```

## Project layout

- `src/data_pipeline.py`: MIND parsing and chronological train/test materialization
- `src/models/two_tower.py`: neural retrieval training and embedding export
- `src/models/ranker.py`: click ranker training/inference
- `src/retrieval/faiss_index.py`: FAISS retrieval with NumPy fallback
- `src/serving/api.py`: in-memory FastAPI service
- `src/serving/online_users.py`: anonymous SQLite profiles and interaction events
- `frontend/`: responsive no-build web client

## Phase 2 evaluation

Train the comparison rankers and evaluate a deterministic sample of held-out users:

```bash
uv run ./scripts/run_phase2.sh
```

The command writes `artifacts/evaluation.json` and `artifacts/error_analysis.json`. With the API running, open <http://127.0.0.1:8000/evaluation> for Recall@k, NDCG@k, MAP@k, Hit Rate@k, ablations, cold-start analysis, and retrieval latency. Set `EVAL_USERS` to adjust the evaluation sample size.

See [PHASE2_REPORT.md](PHASE2_REPORT.md) for the recorded experiment results and tradeoffs.

### Two evaluation regimes

RankFlow keeps benchmark-style and product-style evaluation separate:

- **Official MIND impression ranking** scores only the candidates contained in each `MINDsmall_dev` impression and reports AUC, MRR, NDCG@5, and NDCG@10.
- **Chronological full-catalog evaluation** retrieves from the complete article index and reports Recall@50/100/200, candidate miss rate, retrieval latency, and final ranking metrics.

These regimes measure different tasks. Official MIND impression-ranking metrics must not be directly compared with full-catalog retrieval or ranking metrics.

```bash
# Works with the current chronological split
uv run python -m scripts.evaluate --config configs/evaluation/chronological_full_catalog.json

# Requires data/raw/MINDsmall_dev
uv run python -m scripts.evaluate --config configs/evaluation/official_mind.json
```

Both tracks report cold (`<5` history clicks), medium (`5–19`), and warm (`>=20`) cohorts. Outputs are written separately under `artifacts/evaluation/`.

Official `MINDsmall_dev` evaluation is now available:

| AUC | MRR | NDCG@5 | NDCG@10 | Valid impressions |
|---:|---:|---:|---:|---:|
| 0.5803 | 0.3057 | 0.2888 | 0.3490 | 70,938 |

The corresponding full-catalog dev evaluation produces Recall@200 `0.0123`, candidate miss rate `0.9755`, and NDCG@10 `0.0057`. See [the official benchmark report](reports/OFFICIAL_MIND_BENCHMARK.md) for methodology and cohort results.

## Phase 3 production workflow

```bash
uv run ./scripts/run_phase3.sh
```

This runs the concurrent serving benchmark, held-out A/B replay, and drift check. Serving adds an LRU recommendation cache, `POST /recommend/batch`, optional `recent_clicks` on `POST /recommend`, and `GET /monitoring`. Deployment scaffolding is in `deploy/cloudrun.yaml`.

See [PHASE3_REPORT.md](PHASE3_REPORT.md) for latency, experiment decision, drift findings, and deployment constraints.

## Research-grade experiments

Hard-negative retrieval produced a measurable second iteration:

| Retrieval model | Recall@200 | Downstream NDCG@10 |
|---|---:|---:|
| v1: in-batch negatives | 0.0303 | 0.00947 |
| v2: hard-negative mining | **0.0378** | **0.01167** |

For the original ranker comparison, logistic NDCG@10 is 0.00947 (95% bootstrap CI `[0.00672, 0.01258]`) versus GBDT 0.00666 (`[0.00419, 0.00947]`). The paired randomization test gives `p=0.0046`; ten seeded replays estimate GBDT lift at `-30.0% ± 3.53%`.

The multi-objective re-ranker exposes a relevance/diversity frontier. At diversity weight `0.20`, category coverage increases 48.5% while NDCG decreases 2.8%.

Run the research experiments:

```bash
uv run python -m scripts.statistical_analysis
uv run python -m scripts.mine_hard_negatives
uv run python -m src.models.two_tower_v2
uv run python -m scripts.retrieval_iterations
uv run python -m scripts.multi_objective
```

Serving supports retrieval model versions `v1` and `v2`, shadow top-k overlap logging, activation with `POST /models/activate`, and rollback with `POST /models/rollback`.

Read the full [research-style paper](RESEARCH_PAPER.md) or the publication-ready [technical blog post](BLOG_POST.md).

### Pretrained retrieval encoder

On the official dev full-catalog track, frozen `all-MiniLM-L6-v2` materially improves retrieval:

| Encoder | Recall@200 | Candidate miss rate | Downstream NDCG@10 | Exact-search p99 |
|---|---:|---:|---:|---:|
| Token mean | 0.0123 | 0.9755 | 0.00574 | 0.34 ms |
| Token + hard negatives | 0.0177 | 0.9665 | 0.00693 | 0.39 ms |
| Frozen MiniLM | **0.0384** | **0.9310** | **0.01316** | 2.21 ms |

MiniLM encoded the 65,238-article catalog in 85.6 seconds. Its 384-dimensional artifact is 224.3 MB. The index remains exact `IndexFlatIP`; it is not described as ANN. See [the encoder ablation report](reports/RETRIEVAL_ENCODER_ABLATION.md).
