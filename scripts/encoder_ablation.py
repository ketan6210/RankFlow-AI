"""Evaluate retrieval encoders on an identical full-catalog user sample."""
from __future__ import annotations
import argparse,csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import ndcg_at_k,recall_at_k
from src.retrieval.faiss_index import ArticleIndex
from src.serving.api import Engine,ROOT

def evaluate_version(name,path,engine,relevant,users,max_users,metadata=None):
    artifact=np.load(path);started=time.perf_counter();index=ArticleIndex(artifact["article_ids"],artifact["article_vectors"]);index_seconds=time.perf_counter()-started;user_vectors={str(k):v for k,v in zip(artifact["user_ids"],artifact["user_vectors"])};values=defaultdict(list);latencies=[];evaluated=0
    for user_id in users:
        if user_id not in user_vectors:continue
        started=time.perf_counter();candidates=index.search(user_vectors[user_id],200);latencies.append((time.perf_counter()-started)*1000);article_ids=[x[0] for x in candidates];truth=relevant[user_id];history=engine.histories.get(user_id,[]);categories={engine.articles[x]["category"] for x in history if x in engine.articles};features=[]
        for article_id,score in candidates:
            article=engine.articles.get(article_id)
            if not article:features.append([score,0,0,0]);continue
            features.append([score,engine.recency.get(article_id,0)/engine.recency_denominator,float(article["category"] in categories),np.log1p(engine.popularity[article_id])])
        ranked=[article_ids[i] for i in np.argsort(-np.asarray([engine.ranker.predict(row) for row in features]))]
        for k in (50,100,200):values[f"recall@{k}"].append(recall_at_k(article_ids,truth,k))
        values["candidate_miss_rate"].append(float(not bool(set(article_ids)&truth)));values["downstream_ndcg@10"].append(ndcg_at_k(ranked,truth,10));evaluated+=1
        if evaluated>=max_users:break
    result={"model":name,"users":evaluated,**{key:float(np.mean(items)) for key,items in values.items()},"retrieval_latency_p50_ms":float(np.percentile(latencies,50)),"retrieval_latency_p99_ms":float(np.percentile(latencies,99)),"index_build_seconds":index_seconds,"embedding_artifact_bytes":path.stat().st_size,"dimension":int(artifact["article_vectors"].shape[1])}
    if metadata:result|={"hard_negatives":metadata.get("hard_negatives"),"fine_tuned":metadata.get("fine_tuned"),"article_embedding_seconds":metadata.get("article_embedding_seconds"),"model_parameter_bytes":metadata.get("model_parameter_bytes")}
    return result

def main(max_users):
    engine=Engine();relevant=defaultdict(set)
    with (ROOT/"data/processed/test_interactions.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["clicked"]=="1":relevant[row["user_id"]].add(row["article_id"])
    users=sorted(relevant);versions=[("v1_token_mean",ROOT/"artifacts/embeddings.npz",{"hard_negatives":False,"fine_tuned":True})];v2=ROOT/"artifacts/embeddings_v2.npz"
    if v2.exists() and len(np.load(v2)["article_ids"])==len(engine.articles):versions.append(("v2_token_hard_negatives",v2,{"hard_negatives":True,"fine_tuned":True}))
    minilm_metadata=json.loads((ROOT/"artifacts/retrieval/minilm_frozen_metadata.json").read_text());versions.append(("v3_frozen_minilm",ROOT/"artifacts/embeddings_minilm.npz",minilm_metadata));results=[evaluate_version(name,path,engine,relevant,users,max_users,metadata) for name,path,metadata in versions];payload={"evaluation_mode":"official_dev_full_catalog","sample":"first deterministic eligible users","max_users":max_users,"models":results};output=ROOT/"artifacts/retrieval/encoder_ablation.json";output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();main(a.max_users)
