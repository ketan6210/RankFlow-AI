"""RankFlow Phase 1 FastAPI application."""
from __future__ import annotations
import csv, json, logging, os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.models.ranker import Ranker
from src.retrieval.faiss_index import ArticleIndex
from src.serving.cache import LRUCache
from src.serving.feature_store import FeatureStore
from src.serving.model_registry import RetrievalRegistry

ROOT = Path(__file__).resolve().parents[2]

class RecommendRequest(BaseModel):
    user_id: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=50)
    recent_clicks: list[str] = Field(default_factory=list, max_length=3)

class BatchRecommendRequest(BaseModel):
    user_ids: list[str] = Field(min_length=1, max_length=100)
    limit: int = Field(default=10, ge=1, le=50)

class ModelVersionRequest(BaseModel):
    version: str

class Engine:
    def __init__(self):
        data, artifacts = ROOT / "data/processed", ROOT / "artifacts"
        self.articles = {r["article_id"]: r for r in csv.DictReader((data / "articles.csv").open())}
        self.histories = {r["user_id"]: r["history"].split() for r in csv.DictReader((data / "users.csv").open())}
        self.registry=RetrievalRegistry(artifacts,os.getenv("RANKFLOW_RETRIEVAL_VERSION","v1"),os.getenv("RANKFLOW_SHADOW_VERSION","v2"));primary=self.registry.primary();self.user_vectors=primary["users"];self.index=primary["index"];self.ranker = Ranker.load(artifacts / "ranker.json")
        self.popularity = Counter(); self.recency = {}
        with (data / "train_interactions.csv").open() as handle:
            for r in csv.DictReader(handle):
                if r["clicked"] == "1": self.popularity[r["article_id"]] += 1
                self.recency.setdefault(r["article_id"], len(self.recency))
        self.recency_denominator = max(1, len(self.recency) - 1)
        self.cache=LRUCache();self.feature_store=FeatureStore(self.popularity,self.recency);self.prediction_count=0;self.score_sum=0.0;self.shadow_queries=0;self.shadow_overlap_sum=0.0
    def recommend(self, user_id, limit, recent_clicks=None):
        if user_id not in self.user_vectors: raise KeyError(user_id)
        recent_clicks=[x for x in (recent_clicks or []) if x in self.articles];cache_key=(user_id,limit,tuple(recent_clicks));cached=self.cache.get(cache_key)
        if cached is not None:return cached
        if recent_clicks:self.feature_store.set_recent_clicks(user_id,recent_clicks)
        history = self.feature_store.history(user_id,self.histories.get(user_id, [])); history_set = set(history)
        categories = Counter(self.articles[x]["category"] for x in history if x in self.articles)
        reason_article = next((self.articles[x]["title"] for x in reversed(history) if x in self.articles), "your reading history")
        ranked = []
        for aid, retrieval_score in self.index.search(self.user_vectors[user_id], 220):
            if aid in history_set or aid not in self.articles: continue
            article = self.articles[aid]; features = [retrieval_score, self.recency.get(aid, 0) / self.recency_denominator,
                float(categories[article["category"]] > 0), np.log1p(self.popularity[aid])]
            score = self.ranker.predict(features)
            ranked.append({**article, "score": round(score, 6), "retrieval_score": round(retrieval_score, 6),
                           "why": f"Similar to {reason_article}"})
        results=sorted(ranked, key=lambda x: x["score"], reverse=True)[:limit];self.cache.put(cache_key,results);self.prediction_count+=len(results);self.score_sum+=sum(x["score"] for x in results)
        shadow=self.registry.shadow_model()
        if shadow and user_id in shadow["users"]:
            shadow_ids={aid for aid,_ in shadow["index"].search(shadow["users"][user_id],limit)};self.shadow_queries+=1;self.shadow_overlap_sum+=len(shadow_ids&{x["article_id"] for x in results})/max(1,limit)
        logging.getLogger("rankflow.predictions").info("user=%s count=%d mean_score=%.4f",user_id,len(results),sum(x["score"] for x in results)/max(1,len(results)))
        return results
    def monitoring(self): return {"predictions":self.prediction_count,"mean_prediction_score":self.score_sum/max(1,self.prediction_count),"cache":self.cache.stats(),"features":self.feature_store.describe(),"models":self.registry.status(),"shadow":{"queries":self.shadow_queries,"top_k_overlap":self.shadow_overlap_sum/max(1,self.shadow_queries)}}
    def activate(self,version):
        self.registry.activate(version);primary=self.registry.primary();self.user_vectors=primary["users"];self.index=primary["index"];self.cache=LRUCache();return self.registry.status()

engine = None
@asynccontextmanager
async def lifespan(app):
    global engine; engine = Engine(); yield; engine = None

app = FastAPI(title="RankFlow AI", version="3.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")

@app.get("/health")
def health(): return {"status": "ok", "models_loaded": engine is not None}
@app.get("/articles/{article_id}")
def article(article_id: str):
    if article_id not in engine.articles: raise HTTPException(404, "Article not found")
    return engine.articles[article_id]
@app.post("/recommend")
def recommend(request: RecommendRequest):
    try: results = engine.recommend(request.user_id, request.limit, request.recent_clicks)
    except KeyError: raise HTTPException(404, "Unknown user or user has no click history")
    return {"user_id": request.user_id, "recommendations": results}
@app.post("/recommend/batch")
def recommend_batch(request: BatchRecommendRequest):
    output={}
    for user_id in request.user_ids:
        try:output[user_id]=engine.recommend(user_id,request.limit)
        except KeyError:output[user_id]=[]
    return {"recommendations":output}
@app.get("/users")
def users(limit: int = 100): return {"users": list(engine.user_vectors)[:min(limit, 500)]}
@app.get("/monitoring")
def monitoring(): return engine.monitoring()
@app.get("/models")
def models(): return engine.registry.status()
@app.post("/models/activate")
def activate_model(request: ModelVersionRequest):
    try:return engine.activate(request.version)
    except (ValueError,FileNotFoundError) as exc:raise HTTPException(400,str(exc))
@app.post("/models/rollback")
def rollback_model():return engine.activate("v1")
@app.get("/")
def root(): return FileResponse(ROOT / "frontend/index.html")
@app.get("/evaluation")
def evaluation_page(): return FileResponse(ROOT / "frontend/evaluation.html")
@app.get("/evaluation/results")
def evaluation_results():
    path = ROOT / "artifacts/evaluation.json"
    if not path.exists(): raise HTTPException(503, "Run python -m src.eval.phase2 first")
    return json.loads(path.read_text())
