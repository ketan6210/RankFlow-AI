"""Small content-aware two-tower retriever with in-batch negatives."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

TOKEN = re.compile(r"[a-z0-9]+")


class Pairs(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, index): return self.pairs[index]


class TwoTower(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.user_embedding = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        # Both towers consume article-content tokens; sharing the token table puts
        # history and candidate text in one semantic space while each tower still
        # performs its own pooling and normalization.
        self.article_embedding = self.user_embedding
    def forward(self, user_tokens, user_offsets, article_tokens, article_offsets):
        users = nn.functional.normalize(self.user_embedding(user_tokens, user_offsets), dim=1)
        articles = nn.functional.normalize(self.article_embedding(article_tokens, article_offsets), dim=1)
        return users, articles


def collate(batch):
    users, articles = zip(*batch)
    def flatten(items):
        offsets, flat, cursor = [], [], 0
        for item in items:
            offsets.append(cursor); flat.extend(item); cursor += len(item)
        return torch.tensor(flat), torch.tensor(offsets)
    return *flatten(users), *flatten(articles)


def train(data_dir: Path, artifact_dir: Path, epochs: int, dim: int, max_pairs: int) -> None:
    article_rows = list(csv.DictReader((data_dir / "articles.csv").open(encoding="utf-8")))
    texts = {r["article_id"]: f'{r["category"]} {r["subcategory"]} {r["title"]} {r["abstract"]}' for r in article_rows}
    counts = Counter(t for text in texts.values() for t in TOKEN.findall(text.lower()))
    vocab = {token: i + 1 for i, (token, _) in enumerate(counts.most_common(30000))}; vocab["<unk>"] = 0
    encoded = {aid: [vocab.get(t, 0) for t in TOKEN.findall(text.lower())][:80] or [0] for aid, text in texts.items()}
    histories = {r["user_id"]: r["history"].split() for r in csv.DictReader((data_dir / "users.csv").open())}
    positives = []
    for r in csv.DictReader((data_dir / "train_interactions.csv").open()):
        if r["clicked"] == "1" and r["article_id"] in encoded:
            history_tokens = [tok for aid in histories.get(r["user_id"], [])[-20:] if aid in encoded for tok in encoded[aid][:30]]
            if history_tokens: positives.append((history_tokens[:400], encoded[r["article_id"]]))
            if len(positives) >= max_pairs: break
    if not positives: raise RuntimeError("No train pairs found")
    torch.manual_seed(7); model = TwoTower(len(vocab), dim); optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loader = DataLoader(Pairs(positives), batch_size=128, shuffle=True, collate_fn=collate)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for ut, uo, at, ao in loader:
            users, articles = model(ut, uo, at, ao); logits = users @ articles.T / 0.07
            loss = nn.functional.cross_entropy(logits, torch.arange(len(users)))
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += loss.item()
        print(f"epoch={epoch + 1} loss={total / len(loader):.4f}")
    model.eval()
    def embed_many(token_lists, tower):
        output = []
        for start in range(0, len(token_lists), 512):
            tokens, offsets = collate([(x, x) for x in token_lists[start:start + 512]])[:2]
            with torch.no_grad(): output.append(nn.functional.normalize(tower(tokens, offsets), dim=1).numpy())
        return np.concatenate(output)
    article_ids = list(encoded); article_vectors = embed_many([encoded[x] for x in article_ids], model.article_embedding)
    user_ids, user_tokens = [], []
    for uid, history in histories.items():
        toks = [tok for aid in history[-20:] if aid in encoded for tok in encoded[aid][:30]]
        if toks: user_ids.append(uid); user_tokens.append(toks[:400])
    user_vectors = embed_many(user_tokens, model.user_embedding)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "dim": dim}, artifact_dir / "two_tower.pt")
    np.savez_compressed(artifact_dir / "embeddings.npz", article_ids=np.array(article_ids), article_vectors=article_vectors,
                        user_ids=np.array(user_ids), user_vectors=user_vectors)
    (artifact_dir / "training.json").write_text(json.dumps({"pairs": len(positives), "epochs": epochs, "dim": dim}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data-dir", type=Path, default=Path("data/processed")); p.add_argument("--artifact-dir", type=Path, default=Path("artifacts")); p.add_argument("--epochs", type=int, default=2); p.add_argument("--dim", type=int, default=64); p.add_argument("--max-pairs", type=int, default=50000)
    a = p.parse_args(); train(a.data_dir, a.artifact_dir, a.epochs, a.dim, a.max_pairs)
