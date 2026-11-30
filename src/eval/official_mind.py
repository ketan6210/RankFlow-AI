"""Official benchmark-style evaluation over candidates within each dev impression."""
from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.impressions import read_behaviors
from src.eval.metrics import auc,ndcg_labels_at_k,reciprocal_rank
from src.serving.api import Engine,ROOT

def history_cohort(size):
    if size<5:return "cold"
    if size<20:return "medium"
    return "warm"

def score_impression(engine,row):
    if row.user_id not in engine.user_vectors:return None
    history_categories={engine.articles[x]["category"] for x in row.history if x in engine.articles};pairs=[]
    for article_id,label in zip(row.article_ids,row.labels):
        if article_id not in engine.articles:continue
        article=engine.articles[article_id];position=engine.article_positions.get(article_id);retrieval=float(engine.user_vectors[row.user_id]@engine.index.vectors[position]) if position is not None else 0.0
        features=[retrieval,engine.recency.get(article_id,0)/engine.recency_denominator,float(article["category"] in history_categories),np.log1p(engine.popularity[article_id])]
        pairs.append((label,engine.ranker.predict(features)))
    if not pairs or not any(label for label,_ in pairs):return None
    labels=[x[0] for x in pairs];scores=[x[1] for x in pairs];order=np.argsort(-np.asarray(scores));ranked=[labels[i] for i in order];group_auc=auc(labels,scores)
    return {"auc":group_auc,"mrr":reciprocal_rank(ranked),"ndcg@5":ndcg_labels_at_k(ranked,5),"ndcg@10":ndcg_labels_at_k(ranked,10),"candidates":len(labels)}

def evaluate(behaviors:Path,output:Path,max_impressions=None):
    if not behaviors.exists():raise FileNotFoundError(f"Official MIND dev behaviors not found: {behaviors}. Add MINDsmall_dev or use chronological_full_catalog mode.")
    engine=Engine();engine.article_positions={str(article_id):index for index,article_id in enumerate(engine.index.ids)};values=defaultdict(list);cohorts=defaultdict(lambda:defaultdict(list));processed=0;skipped=0
    for row in read_behaviors(behaviors):
        result=score_impression(engine,row)
        if result is None:skipped+=1;continue
        cohort=history_cohort(len(row.history))
        for metric in ("auc","mrr","ndcg@5","ndcg@10"):
            if result[metric] is not None:values[metric].append(result[metric]);cohorts[cohort][metric].append(result[metric])
        processed+=1
        if max_impressions and processed>=max_impressions:break
    metrics={name:float(np.mean(items)) for name,items in values.items()};cohort_metrics={name:{metric:float(np.mean(items)) for metric,items in grouped.items()}|{"impressions":len(next(iter(grouped.values()),[]))} for name,grouped in cohorts.items()};payload={"evaluation_mode":"official_mind","task":"impression_ranking","metrics":metrics,"cohorts":cohort_metrics,"impressions_evaluated":processed,"impressions_skipped":skipped,"methodology":"Candidates are restricted to each official MIND dev impression; metrics are macro-averaged over valid impressions."};output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--behaviors",type=Path,default=ROOT/"data/raw/MINDsmall_dev/behaviors.tsv");p.add_argument("--output",type=Path,default=ROOT/"artifacts/evaluation/official_mind_metrics.json");p.add_argument("--max-impressions",type=int);a=p.parse_args();evaluate(a.behaviors,a.output,a.max_impressions)
