"""Train and apply a logistic click ranker on retrieval and context features."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

FEATURES = ["retrieval_score", "recency", "category_match", "popularity"]

def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

class Ranker:
    def __init__(self, weights, mean, scale): self.weights, self.mean, self.scale = map(lambda x: np.asarray(x, dtype=float), (weights, mean, scale))
    def predict(self, features):
        x = (np.asarray(features, dtype=float) - self.mean) / self.scale
        return float(sigmoid(np.r_[1.0, x] @ self.weights))
    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text()); return cls(d["weights"], d["mean"], d["scale"])

def train(data_dir: Path, artifact_dir: Path):
    emb = np.load(artifact_dir / "embeddings.npz"); avec = {str(k): v for k, v in zip(emb["article_ids"], emb["article_vectors"])}; uvec = {str(k): v for k, v in zip(emb["user_ids"], emb["user_vectors"])}
    articles = {r["article_id"]: r for r in csv.DictReader((data_dir / "articles.csv").open())}
    histories = {r["user_id"]: r["history"].split() for r in csv.DictReader((data_dir / "users.csv").open())}
    rows = list(csv.DictReader((data_dir / "train_interactions.csv").open())); popularity = Counter(r["article_id"] for r in rows if r["clicked"] == "1")
    category_history = defaultdict(Counter)
    for uid, hist in histories.items():
        for aid in hist:
            if aid in articles: category_history[uid][articles[aid]["category"]] += 1
    first_seen = {}; ordered_ids = []
    for r in rows:
        if r["article_id"] not in first_seen: first_seen[r["article_id"]] = len(first_seen)
    denom = max(1, len(first_seen) - 1); x, y = [], []
    for r in rows[:300000]:
        aid, uid = r["article_id"], r["user_id"]
        if aid not in avec or uid not in uvec: continue
        x.append([float(uvec[uid] @ avec[aid]), first_seen.get(aid, 0) / denom,
                  float(category_history[uid][articles[aid]["category"]] > 0), np.log1p(popularity[aid])])
        y.append(float(r["clicked"]))
    x, y = np.asarray(x), np.asarray(y); mean, scale = x.mean(0), x.std(0) + 1e-6; z = (x - mean) / scale; design = np.c_[np.ones(len(z)), z]; w = np.zeros(design.shape[1])
    # Elementwise reduction avoids platform-specific BLAS overflow warnings seen
    # with a very tall, highly imbalanced impression matrix.
    for _ in range(400):
        error = sigmoid(np.sum(design * w, axis=1)) - y
        gradient = (design * error[:, None]).mean(axis=0) + 1e-4 * w
        w -= 0.2 * gradient
    artifact_dir.mkdir(exist_ok=True); (artifact_dir / "ranker.json").write_text(json.dumps({"weights": w.tolist(), "mean": mean.tolist(), "scale": scale.tolist(), "features": FEATURES, "training_rows": len(y)}, indent=2))
    print(f"trained ranker on {len(y)} impressions; positive_rate={y.mean():.4f}")

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir", type=Path, default=Path("data/processed")); p.add_argument("--artifact-dir", type=Path, default=Path("artifacts")); a=p.parse_args(); train(a.data_dir,a.artifact_dir)
