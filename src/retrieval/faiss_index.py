"""FAISS inner-product index with a NumPy fallback for portability."""
from __future__ import annotations
import numpy as np

class ArticleIndex:
    def __init__(self, ids, vectors):
        self.ids, self.vectors = np.asarray(ids), np.asarray(vectors, dtype="float32")
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.vectors.shape[1]); self.index.add(self.vectors)
        except ImportError:
            self.index = None
    def search(self, vector, k=200):
        k = min(k, len(self.ids)); query = np.asarray(vector, dtype="float32").reshape(1, -1)
        if self.index is not None: scores, indices = self.index.search(query, k)
        else:
            all_scores = self.vectors @ query[0]; indices = np.argpartition(-all_scores, k - 1)[:k]; indices = indices[np.argsort(-all_scores[indices])][None, :]; scores = all_scores[indices]
        return [(str(self.ids[i]), float(s)) for i, s in zip(indices[0], scores[0])]
