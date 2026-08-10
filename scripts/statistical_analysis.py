"""Bootstrap confidence intervals, paired tests, and multi-seed replay variance."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import ndcg_at_k
from src.models.portable_gbdt import PortableGBDT
from src.serving.api import Engine,ROOT

def interval(values,rng,resamples=5000):
    values=np.asarray(values); means=np.empty(resamples)
    for i in range(resamples):means[i]=rng.choice(values,len(values),replace=True).mean()
    return {"mean":float(values.mean()),"ci95":[float(x) for x in np.percentile(means,[2.5,97.5])],"bootstrap_resamples":resamples}

def main(max_users):
    engine=Engine();tree=PortableGBDT.load(ROOT/"artifacts/portable_gbdt.json");relevant=defaultdict(set)
    with (ROOT/"data/processed/test_interactions.csv").open() as h:
        for row in csv.DictReader(h):
            if row["clicked"]=="1" and row["user_id"] in engine.user_vectors:relevant[row["user_id"]].add(row["article_id"])
    scores={"retrieval":[],"logistic":[],"gbdt":[]};uids=[]
    for uid in sorted(relevant)[:max_users]:
        candidates=engine.index.search(engine.user_vectors[uid],200);aids=[x[0] for x in candidates];history=engine.histories.get(uid,[]);cats={engine.articles[x]["category"] for x in history if x in engine.articles};features=np.asarray([[score,engine.recency.get(aid,0)/engine.recency_denominator,float(engine.articles[aid]["category"] in cats),np.log1p(engine.popularity[aid])] for aid,score in candidates],dtype="float32")
        orders={"retrieval":aids,"logistic":[aids[i] for i in np.argsort(-np.asarray([engine.ranker.predict(x) for x in features]))],"gbdt":[aids[i] for i in np.argsort(-tree.predict_proba(features))]}
        for name,order in orders.items():scores[name].append(ndcg_at_k(order,relevant[uid],10))
        uids.append(uid)
    rng=np.random.default_rng(2026);summary={name:interval(values,rng) for name,values in scores.items()};difference=np.asarray(scores["logistic"])-np.asarray(scores["gbdt"]);observed=float(difference.mean());null=np.empty(10000)
    for i in range(len(null)):null[i]=(difference*rng.choice([-1,1],len(difference))).mean()
    paired={"comparison":"logistic_minus_gbdt","mean_difference":observed,"ci95":interval(difference,rng)["ci95"],"paired_randomization_p_value":float((np.sum(np.abs(null)>=abs(observed))+1)/(len(null)+1))}
    seeds=[]
    for seed in range(10):
        srng=np.random.default_rng(seed);idx=srng.choice(len(uids),int(.8*len(uids)),replace=False);a=np.asarray(scores["logistic"])[idx].mean();b=np.asarray(scores["gbdt"])[idx].mean();seeds.append({"seed":seed,"control_ndcg@10":float(a),"treatment_ndcg@10":float(b),"lift_pct":float(100*(b-a)/max(a,1e-12))})
    lifts=np.asarray([x["lift_pct"] for x in seeds]);result={"users":len(uids),"metrics":summary,"paired_test":paired,"multi_seed_replay":{"runs":seeds,"lift_mean_pct":float(lifts.mean()),"lift_std_pct":float(lifts.std(ddof=1))}}
    Path("artifacts/statistical_analysis.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();main(a.max_users)
