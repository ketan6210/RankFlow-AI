"""Measure relevance/diversity Pareto tradeoffs for greedy feed re-ranking."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import ndcg_at_k
from src.serving.api import Engine,ROOT

def diverse_order(aids,scores,categories,weight,k=10):
    remaining=list(range(len(aids)));chosen=[];seen=set();lo,hi=min(scores),max(scores);normalized=[(x-lo)/max(hi-lo,1e-9) for x in scores]
    while remaining and len(chosen)<k:
        best=max(remaining,key=lambda i:(1-weight)*normalized[i]+weight*float(categories[i] not in seen));remaining.remove(best);chosen.append(aids[best]);seen.add(categories[best])
    return chosen
def main(max_users):
    engine=Engine();relevant=defaultdict(set)
    with (ROOT/"data/processed/test_interactions.csv").open() as h:
        for r in csv.DictReader(h):
            if r["clicked"]=="1" and r["user_id"] in engine.user_vectors:relevant[r["user_id"]].add(r["article_id"])
    weights=[0,.05,.1,.2,.3,.4];values={w:{"ndcg":[],"coverage":[]} for w in weights}
    for uid in sorted(relevant)[:max_users]:
        candidates=engine.index.search(engine.user_vectors[uid],200);aids=[x[0] for x in candidates];history=engine.histories.get(uid,[]);affinity={engine.articles[x]["category"] for x in history if x in engine.articles};features=[[score,engine.recency.get(aid,0)/engine.recency_denominator,float(engine.articles[aid]["category"] in affinity),np.log1p(engine.popularity[aid])] for aid,score in candidates];scores=[engine.ranker.predict(x) for x in features];categories=[engine.articles[x]["category"] for x in aids]
        for weight in weights:
            ranked=diverse_order(aids,scores,categories,weight);values[weight]["ndcg"].append(ndcg_at_k(ranked,relevant[uid],10));values[weight]["coverage"].append(len({engine.articles[x]["category"] for x in ranked})/10)
    points=[]
    for weight in weights:points.append({"diversity_weight":weight,"ndcg@10":float(np.mean(values[weight]["ndcg"])),"category_coverage@10":float(np.mean(values[weight]["coverage"]))})
    base=points[0]
    for point in points:point["ndcg_change_pct"]=float(100*(point["ndcg@10"]-base["ndcg@10"])/max(base["ndcg@10"],1e-12));point["coverage_change_pct"]=float(100*(point["category_coverage@10"]-base["category_coverage@10"])/max(base["category_coverage@10"],1e-12))
    acceptable=[point for point in points if point["ndcg_change_pct"]>=-3]
    result={"objective":"maximize category coverage subject to <=3% NDCG degradation","users":max_users,"pareto_points":points,"recommended_weight":max(acceptable,key=lambda x:x["category_coverage@10"])["diversity_weight"]};Path("artifacts/multi_objective.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();main(a.max_users)
