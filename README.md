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
- `frontend/`: responsive no-build web client

## Phase 2 evaluation

Train the comparison rankers and evaluate a deterministic sample of held-out users:

```bash
uv run ./scripts/run_phase2.sh
```

The command writes `artifacts/evaluation.json` and `artifacts/error_analysis.json`. With the API running, open <http://127.0.0.1:8000/evaluation> for Recall@k, NDCG@k, MAP@k, Hit Rate@k, ablations, cold-start analysis, and retrieval latency. Set `EVAL_USERS` to adjust the evaluation sample size.

See [PHASE2_REPORT.md](PHASE2_REPORT.md) for the recorded experiment results and tradeoffs.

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
