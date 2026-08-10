"""Run real offline metrics, ablations, cold-start and error analysis."""
from __future__ import annotations
import argparse,csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import recall_at_k,ndcg_at_k,average_precision_at_k,hit_rate_at_k
from src.serving.api import Engine

def evaluate(output:Path,max_users:int):
    engine=Engine(); root=Path(__file__).resolve().parents[2]; relevant=defaultdict(set)
    with (root/"data/processed/test_interactions.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["clicked"]=="1" and r["user_id"] in engine.user_vectors: relevant[r["user_id"]].add(r["article_id"])
    users=sorted(relevant)[:max_users]; popularity_order=[aid for aid,_ in engine.popularity.most_common(200)]
    comparison=json.loads((root/"artifacts/ranker_comparison.json").read_text())
    from src.models.portable_gbdt import PortableGBDT
    booster=PortableGBDT.load(root/"artifacts/portable_gbdt.json");tree_predict=booster.predict_proba
    values=defaultdict(list); errors=[]; latencies=[]
    for uid in users:
        started=time.perf_counter(); candidates=engine.index.search(engine.user_vectors[uid],200);latencies.append((time.perf_counter()-started)*1000)
        aids=[a for a,_ in candidates]; history=engine.histories.get(uid,[]); cats={engine.articles[a]["category"] for a in history if a in engine.articles}; feats=[]
        for aid,score in candidates:
            article=engine.articles[aid];feats.append([score,engine.recency.get(aid,0)/engine.recency_denominator,float(article["category"] in cats),np.log1p(engine.popularity[aid])])
        feats=np.asarray(feats,dtype="float32"); logistic=sorted(zip(aids,[engine.ranker.predict(x) for x in feats]),key=lambda z:z[1],reverse=True);tree_order=[aids[i] for i in np.argsort(-tree_predict(feats))]
        orders={"retrieval":aids,"logistic":[x[0] for x in logistic],"tree":tree_order,"popularity":popularity_order}; rel=relevant[uid]
        for name,ranked in orders.items():
            for k in (5,10): values[f"{name}.ndcg@{k}"].append(ndcg_at_k(ranked,rel,k));values[f"{name}.map@{k}"].append(average_precision_at_k(ranked,rel,k));values[f"{name}.hit_rate@{k}"].append(hit_rate_at_k(ranked,rel,k))
            if name in ("retrieval","popularity"):
                for k in (50,100,200): values[f"{name}.recall@{k}"].append(recall_at_k(ranked,rel,k))
        bucket="cold" if len(history)<5 else "warm";values[f"{bucket}.ndcg@10"].append(ndcg_at_k(tree_order,rel,10))
        if len(errors)<15 and not hit_rate_at_k(tree_order,rel,10):
            true=list(rel)[:3];top=tree_order[:3];errors.append({"user_id":uid,"history_size":len(history),"failure_type":"candidate miss" if not set(aids)&rel else "ranking miss","clicked_test":[engine.articles.get(a,{}).get("title",a) for a in true],"recommended":[engine.articles[a]["title"] for a in top]})
    metrics={k:float(np.mean(v)) for k,v in values.items() if v}; metrics["retrieval_latency_ms_p50"]=float(np.percentile(latencies,50));metrics["retrieval_latency_ms_p99"]=float(np.percentile(latencies,99));metrics["users_evaluated"]=len(users)
    base=metrics.get("retrieval.ndcg@10",0); metrics["ranking_lift_ndcg@10_pct"]=None if base==0 else 100*(metrics.get("tree.ndcg@10",0)-base)/base;pop=metrics.get("popularity.ndcg@10",0);metrics["two_tower_lift_over_popularity_pct"]=None if pop==0 else 100*(base-pop)/pop
    payload={"metrics":metrics,"ranker_validation":comparison,"errors":errors,"methodology":{"user_sample":"deterministic eligible user IDs","max_users":max_users,"list_ranking_backend":"portable_gbdt","test_split":json.loads((root/"data/processed/stats.json").read_text())["split"]}}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,indent=2));(output.parent/"error_analysis.json").write_text(json.dumps(errors,indent=2));print(json.dumps(metrics,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("artifacts/evaluation.json"));p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();evaluate(a.output,a.max_users)
