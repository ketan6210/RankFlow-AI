"""Compare retrieval versions on identical held-out users."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.eval.metrics import recall_at_k,ndcg_at_k
from src.retrieval.faiss_index import ArticleIndex
from src.serving.api import Engine,ROOT

def main(max_users):
    engine=Engine();relevant=defaultdict(set)
    with (ROOT/"data/processed/test_interactions.csv").open() as h:
        for r in csv.DictReader(h):
            if r["clicked"]=="1" and r["user_id"] in engine.user_vectors:relevant[r["user_id"]].add(r["article_id"])
    versions={"v1_in_batch":np.load(ROOT/"artifacts/embeddings.npz"),"v2_hard_negatives":np.load(ROOT/"artifacts/embeddings_v2.npz")};result={}
    for name,emb in versions.items():
        index=ArticleIndex(emb["article_ids"],emb["article_vectors"]);users={str(k):v for k,v in zip(emb["user_ids"],emb["user_vectors"])};recalls=[];ndcgs=[]
        for uid in sorted(relevant)[:max_users]:
            candidates=index.search(users[uid],200);aids=[x[0] for x in candidates];history=engine.histories.get(uid,[]);cats={engine.articles[x]["category"] for x in history if x in engine.articles};features=[[score,engine.recency.get(aid,0)/engine.recency_denominator,float(engine.articles[aid]["category"] in cats),np.log1p(engine.popularity[aid])] for aid,score in candidates];ranked=[aids[i] for i in np.argsort(-np.asarray([engine.ranker.predict(x) for x in features]))];recalls.append(recall_at_k(aids,relevant[uid],200));ndcgs.append(ndcg_at_k(ranked,relevant[uid],10))
        result[name]={"users":len(recalls),"recall@200":float(np.mean(recalls)),"downstream_logistic_ndcg@10":float(np.mean(ndcgs))}
    Path("artifacts/retrieval_iterations.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--max-users",type=int,default=2000);a=p.parse_args();main(a.max_users)
