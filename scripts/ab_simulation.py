"""Replay held-out clicks against Phase 1 logistic and Phase 2 GBDT rankings."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import ndcg_at_k,hit_rate_at_k
from src.models.portable_gbdt import PortableGBDT
from src.serving.api import Engine,ROOT

def main(max_users):
    engine=Engine();model=PortableGBDT.load(ROOT/"artifacts/portable_gbdt.json");relevant=defaultdict(set)
    with (ROOT/"data/processed/test_interactions.csv").open() as h:
        for r in csv.DictReader(h):
            if r["clicked"]=="1" and r["user_id"] in engine.user_vectors:relevant[r["user_id"]].add(r["article_id"])
    a=[];b=[];ctr_a=[];ctr_b=[]
    for uid in sorted(relevant)[:max_users]:
        candidates=engine.index.search(engine.user_vectors[uid],200);aids=[x[0] for x in candidates];history=engine.histories.get(uid,[]);cats={engine.articles[x]["category"] for x in history if x in engine.articles};features=np.asarray([[score,engine.recency.get(aid,0)/engine.recency_denominator,float(engine.articles[aid]["category"] in cats),np.log1p(engine.popularity[aid])] for aid,score in candidates],dtype="float32")
        order_a=[aids[i] for i in np.argsort(-np.asarray([engine.ranker.predict(x) for x in features]))];order_b=[aids[i] for i in np.argsort(-model.predict_proba(features))];rel=relevant[uid];a.append(ndcg_at_k(order_a,rel,10));b.append(ndcg_at_k(order_b,rel,10));ctr_a.append(hit_rate_at_k(order_a,rel,10));ctr_b.append(hit_rate_at_k(order_b,rel,10))
    result={"hypothesis":"Phase 2 GBDT improves NDCG@10 over the Phase 1 logistic ranker","users":len(a),"control":"phase1_logistic","treatment":"phase2_gbdt","control_ndcg@10":float(np.mean(a)),"treatment_ndcg@10":float(np.mean(b)),"ndcg_lift_pct":float(100*(np.mean(b)-np.mean(a))/max(np.mean(a),1e-9)),"control_ctr_proxy":float(np.mean(ctr_a)),"treatment_ctr_proxy":float(np.mean(ctr_b)),"decision":"ship" if np.mean(b)>np.mean(a) else "keep_control"}
    Path("artifacts/ab_simulation.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();main(a.max_users)
