"""Versioned retrieval artifact loader with explicit rollback support."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from src.retrieval.faiss_index import ArticleIndex

class RetrievalRegistry:
    FILES={"v1":"embeddings.npz","v2":"embeddings_v2.npz"}
    def __init__(self,artifact_dir:Path,active="v1",shadow="v2"):
        self.artifact_dir=artifact_dir;self.loaded={};self.active=active;self.shadow=shadow if (artifact_dir/self.FILES.get(shadow,"")).exists() else None;self.activate(active)
    def _load(self,version):
        if version not in self.FILES:raise ValueError(f"Unknown model version: {version}")
        if version not in self.loaded:
            emb=np.load(self.artifact_dir/self.FILES[version]);self.loaded[version]={"users":{str(k):v for k,v in zip(emb["user_ids"],emb["user_vectors"])},"index":ArticleIndex(emb["article_ids"],emb["article_vectors"])}
        return self.loaded[version]
    def activate(self,version):self._load(version);self.active=version
    def rollback(self):self.activate("v1")
    def primary(self):return self._load(self.active)
    def shadow_model(self):return self._load(self.shadow) if self.shadow and self.shadow!=self.active else None
    def status(self):return {"active":self.active,"shadow":self.shadow,"available":[v for v,f in self.FILES.items() if (self.artifact_dir/f).exists()]}
