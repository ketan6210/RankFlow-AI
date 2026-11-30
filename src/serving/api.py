"""RankFlow Phase 1 FastAPI application."""
from __future__ import annotations
import csv, json, logging, os, re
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
from src.serving.online_users import OnlineUserStore
from src.serving.live_news import GuardianClient, LiveNewsError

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

class InterestRequest(BaseModel):
    interests: list[str] = Field(min_length=1,max_length=10)

class InteractionRequest(BaseModel):
    user_id: str
    session_id: str
    article_id: str
    event_type: str = "ARTICLE_CLICK"

class SearchRequest(BaseModel):
    user_id: str
    query: str = Field(min_length=1,max_length=100)
    limit: int = Field(default=20,ge=1,le=50)

class Engine:
    def __init__(self):
        data, artifacts = ROOT / "data/processed", ROOT / "artifacts"
        self.articles = {r["article_id"]: r for r in csv.DictReader((data / "articles.csv").open())}
        self.histories = {r["user_id"]: r["history"].split() for r in csv.DictReader((data / "users.csv").open())}
        self.registry=RetrievalRegistry(artifacts,os.getenv("RANKFLOW_RETRIEVAL_VERSION","v1"),os.getenv("RANKFLOW_SHADOW_VERSION","v2"));primary=self.registry.primary();self.user_vectors=primary["users"];self.index=primary["index"];self.article_positions={str(article_id):i for i,article_id in enumerate(self.index.ids)};self.ranker = Ranker.load(artifacts / "ranker.json")
        self.popularity = Counter(); self.recency = {}
        with (data / "train_interactions.csv").open() as handle:
            for r in csv.DictReader(handle):
                if r["clicked"] == "1": self.popularity[r["article_id"]] += 1
                self.recency.setdefault(r["article_id"], len(self.recency))
        self.recency_denominator = max(1, len(self.recency) - 1)
        self.cache=LRUCache();self.feature_store=FeatureStore(self.popularity,self.recency);self.prediction_count=0;self.score_sum=0.0;self.shadow_queries=0;self.shadow_overlap_sum=0.0
        self.category_centroids={}
        for category in {row["category"] for row in self.articles.values()}:
            positions=[self.article_positions[aid] for aid,row in self.articles.items() if row["category"]==category and aid in self.article_positions]
            if positions:
                vector=self.index.vectors[positions].mean(0);self.category_centroids[category]=vector/max(np.linalg.norm(vector),1e-9)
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
        self.registry.activate(version);primary=self.registry.primary();self.user_vectors=primary["users"];self.index=primary["index"];self.article_positions={str(article_id):i for i,article_id in enumerate(self.index.ids)};self.cache=LRUCache();return self.registry.status()
    def search_articles(self,query,limit=20):
        terms=set(re.findall(r"[a-z0-9]+",query.lower()))
        scored=[]
        for article_id,article in self.articles.items():
            text=f'{article["title"]} {article["abstract"]} {article["category"]} {article["subcategory"]}'.lower();score=sum(text.count(term) for term in terms)
            if score:scored.append((score,self.popularity[article_id],article_id))
        return [{**self.articles[article_id],"search_score":score} for score,_,article_id in sorted(scored,reverse=True)[:limit]]
    def online_vector(self,user):
        signals=[];weights=[]
        for interest in user["selected_interests"]:
            vector=self.category_centroids.get(interest.lower())
            if vector is not None:signals.append(vector);weights.append(1.0)
        for query in user["search_history"][-3:]:
            results=self.search_articles(query,5);vectors=[self.index.vectors[self.article_positions[x["article_id"]]] for x in results if x["article_id"] in self.article_positions]
            if vectors:signals.append(np.mean(vectors,axis=0));weights.append(1.2)
        for age,article_id in enumerate(reversed(user["clicked_article_ids"][-10:])):
            position=self.article_positions.get(article_id)
            if position is not None:signals.append(self.index.vectors[position]);weights.append(2.0/(1+.2*age))
        if not signals:
            popular=[self.article_positions[x] for x,_ in self.popularity.most_common(50) if x in self.article_positions];vector=self.index.vectors[popular].mean(0)
        else:vector=np.average(np.asarray(signals),axis=0,weights=np.asarray(weights))
        return (vector/max(np.linalg.norm(vector),1e-9)).astype("float32")
    def recommend_online(self,user,limit=10):
        vector=self.online_vector(user);excluded=set(user["clicked_article_ids"]);preferred={x.lower() for x in user["selected_interests"]};ranked=[]
        for article_id,retrieval_score in self.index.search(vector,300):
            if article_id in excluded or article_id not in self.articles:continue
            article=self.articles[article_id];category_match=float(article["category"].lower() in preferred);features=[retrieval_score,self.recency.get(article_id,0)/self.recency_denominator,category_match,np.log1p(self.popularity[article_id])];score=self.ranker.predict(features);reason=f'Matches your {article["category"].title()} interest' if category_match else ("Related to your recent reading" if user["clicked_article_ids"] else "Relevant to your selected interests")
            ranked.append({**article,"score":round(score,6),"retrieval_score":round(retrieval_score,6),"why":reason})
        return sorted(ranked,key=lambda row:row["score"],reverse=True)[:limit]

engine = None
online_users=OnlineUserStore(ROOT/"artifacts/online_users.db")
live_news=GuardianClient()
@asynccontextmanager
async def lifespan(app):
    global engine; engine = Engine(); yield; engine = None

app = FastAPI(title="RankFlow AI", version="3.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")

@app.middleware("http")
async def disable_demo_cache(request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/interactive-v4") or request.url.path.startswith(("/article", "/static/")):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response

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
@app.get("/profiles")
def profiles(limit: int = 12):
    output=[]
    for user_id in list(engine.user_vectors)[:min(limit,50)]:
        history=engine.histories.get(user_id,[]);categories=Counter(engine.articles[x]["category"] for x in history if x in engine.articles);top=[name.title() for name,_ in categories.most_common(2)]
        focus=" & ".join(top) if top else "General news"
        output.append({"user_id":user_id,"label":f"{focus} reader","history_size":len(history)})
    return {"profiles":output}
@app.post("/api/users/session")
def create_session(): return online_users.create()
@app.get("/api/users/{user_id}")
def online_user(user_id:str):
    user=online_users.get(user_id)
    if not user:raise HTTPException(404,"Anonymous user not found")
    return user
@app.post("/api/users/{user_id}/interests")
def save_interests(user_id:str,request:InterestRequest):
    allowed=set(engine.category_centroids);interests=[value.lower() for value in request.interests if value.lower() in allowed]
    if not interests:raise HTTPException(400,"Select categories available in the MIND catalog")
    try:return online_users.set_interests(user_id,interests)
    except KeyError:raise HTTPException(404,"Anonymous user not found")
@app.get("/api/users/{user_id}/recommendations")
def online_recommendations(user_id:str,limit:int=10):
    try:user=online_users.require(user_id)
    except KeyError:raise HTTPException(404,"Anonymous user not found")
    return {"user_id":user_id,"model_version":engine.registry.active,"recommendations":engine.recommend_online(user,min(50,max(1,limit)))}
@app.post("/api/interactions")
def interaction(request:InteractionRequest):
    if request.event_type!="ARTICLE_CLICK":raise HTTPException(400,"Only ARTICLE_CLICK is currently supported")
    if request.article_id not in engine.articles:raise HTTPException(404,"Article not found")
    try:user=online_users.add_click(request.user_id,request.session_id,request.article_id)
    except KeyError:raise HTTPException(404,"Anonymous user not found")
    return {"recorded":True,"user":user,"recommendations":engine.recommend_online(user,10)}
@app.post("/api/search")
def online_search(request:SearchRequest):
    try:online_users.add_search(request.user_id,request.query)
    except KeyError:raise HTTPException(404,"Anonymous user not found")
    return {"query":request.query,"results":engine.search_articles(request.query,request.limit)}
@app.post("/api/users/{user_id}/reset")
def reset_online_user(user_id:str):
    try:return online_users.reset(user_id)
    except KeyError:raise HTTPException(404,"Anonymous user not found")
@app.get("/api/categories")
def categories():return {"categories":sorted(engine.category_centroids)}
@app.get("/api/live-news")
def guardian_feed(user_id:str,limit:int=10):
    try:user=online_users.require(user_id);return {"source":"The Guardian","articles":live_news.search(user["selected_interests"],limit)}
    except KeyError:raise HTTPException(404,"Anonymous user not found")
    except LiveNewsError as exc:raise HTTPException(503,str(exc))
@app.get("/api/live-article")
def guardian_article(id:str):
    try:return live_news.article(id)
    except LiveNewsError as exc:raise HTTPException(503,str(exc))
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
@app.get("/interactive-v4")
def interactive_v4(): return FileResponse(ROOT / "frontend/index.html")
@app.get("/article-view")
def article_view(): return FileResponse(ROOT / "frontend/article.html")
@app.get("/article/{article_id}")
def article_page(article_id:str):return FileResponse(ROOT / "frontend/article.html")
@app.get("/live-article")
def live_article_page():return FileResponse(ROOT / "frontend/live-article.html")
@app.get("/ml-playground")
def ml_playground():return FileResponse(ROOT / "frontend/playground.html")
@app.get("/evaluation")
def evaluation_page(): return FileResponse(ROOT / "frontend/evaluation.html")
@app.get("/evaluation/results")
def evaluation_results():
    path = ROOT / "artifacts/evaluation.json"
    if not path.exists(): raise HTTPException(503, "Run python -m src.eval.phase2 first")
    return json.loads(path.read_text())
