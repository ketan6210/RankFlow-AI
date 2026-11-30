"""Full-catalog retrieval and ranking evaluation, separate from MIND benchmark."""
from __future__ import annotations
import argparse,csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import average_precision_at_k,hit_rate_at_k,ndcg_at_k,recall_at_k
from src.serving.api import Engine,ROOT

def cohort(history_size):
    if history_size<5:return "cold"
    if history_size<20:return "medium"
    return "warm"

def evaluate(interactions:Path,output:Path,max_users=2000,candidate_count=200):
    engine=Engine();relevant=defaultdict(set)
    with interactions.open() as handle:
        for row in csv.DictReader(handle):
            if row["clicked"]=="1" and row["user_id"] in engine.user_vectors:relevant[row["user_id"]].add(row["article_id"])
    users=sorted(relevant)[:max_users];overall=defaultdict(list);cohorts=defaultdict(lambda:defaultdict(list));latencies=[]
    for user_id in users:
        started=time.perf_counter();candidates=engine.index.search(engine.user_vectors[user_id],candidate_count);latencies.append((time.perf_counter()-started)*1000);article_ids=[x[0] for x in candidates];history=engine.histories.get(user_id,[]);categories={engine.articles[x]["category"] for x in history if x in engine.articles};features=[]
        for article_id,score in candidates:
            article=engine.articles[article_id];features.append([score,engine.recency.get(article_id,0)/engine.recency_denominator,float(article["category"] in categories),np.log1p(engine.popularity[article_id])])
        ranked=[article_ids[i] for i in np.argsort(-np.asarray([engine.ranker.predict(x) for x in features]))];truth=relevant[user_id];name=cohort(len(history));metrics={}
        for k in (50,100,200):metrics[f"recall@{k}"]=recall_at_k(article_ids,truth,k)
        metrics["candidate_miss_rate"]=float(not bool(set(article_ids)&truth))
        for k in (5,10):metrics[f"ndcg@{k}"]=ndcg_at_k(ranked,truth,k);metrics[f"map@{k}"]=average_precision_at_k(ranked,truth,k);metrics[f"hit_rate@{k}"]=hit_rate_at_k(ranked,truth,k)
        for metric,value in metrics.items():overall[metric].append(value);cohorts[name][metric].append(value)
    summary={metric:float(np.mean(values)) for metric,values in overall.items()};summary|={"retrieval_latency_ms_p50":float(np.percentile(latencies,50)),"retrieval_latency_ms_p95":float(np.percentile(latencies,95)),"retrieval_latency_ms_p99":float(np.percentile(latencies,99)),"users_evaluated":len(users)};cohort_summary={name:{metric:float(np.mean(values)) for metric,values in grouped.items()}|{"users":len(next(iter(grouped.values()),[]))} for name,grouped in cohorts.items()};payload={"evaluation_mode":"chronological_full_catalog","task":"full_catalog_retrieval_and_ranking","metrics":summary,"cohorts":cohort_summary,"methodology":"Candidates are retrieved from the complete article index. These metrics must not be compared directly with official impression-ranking metrics."};output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--interactions",type=Path,default=ROOT/"data/processed/test_interactions.csv");p.add_argument("--output",type=Path,default=ROOT/"artifacts/evaluation/full_catalog_metrics.json");p.add_argument("--max-users",type=int,default=2000);p.add_argument("--candidate-count",type=int,default=200);a=p.parse_args();evaluate(a.interactions,a.output,a.max_users,a.candidate_count)
