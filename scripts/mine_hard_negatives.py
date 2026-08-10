"""Mine high-scoring unclicked articles in a FAISS-only process."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import faiss
import numpy as np

def main(data_dir,artifact_dir,max_pairs):
    histories={r["user_id"]:set(r["history"].split()) for r in csv.DictReader((data_dir/"users.csv").open())};wanted=[];seen=set();positives=0
    with (data_dir/"train_interactions.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["clicked"]=="1":
                positives+=1
                if row["user_id"] not in seen:wanted.append(row["user_id"]);seen.add(row["user_id"])
                if positives>=max_pairs:break
    emb=np.load(artifact_dir/"embeddings.npz");article_ids=np.asarray(emb["article_ids"]);user_vectors={str(k):v for k,v in zip(emb["user_ids"],emb["user_vectors"])};index=faiss.IndexFlatIP(emb["article_vectors"].shape[1]);index.add(np.asarray(emb["article_vectors"],dtype="float32"));hard={}
    eligible=[uid for uid in wanted if uid in user_vectors]
    for start in range(0,len(eligible),1024):
        batch=eligible[start:start+1024];queries=np.asarray([user_vectors[x] for x in batch],dtype="float32");_,indices=index.search(queries,30)
        for uid,row in zip(batch,indices):hard[uid]=next((str(article_ids[i]) for i in row if str(article_ids[i]) not in histories[uid]),None)
    (artifact_dir/"hard_negatives.json").write_text(json.dumps(hard));print(json.dumps({"users_mined":len(hard),"positive_pair_budget":max_pairs},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-dir",type=Path,default=Path("data/processed"));p.add_argument("--artifact-dir",type=Path,default=Path("artifacts"));p.add_argument("--max-pairs",type=int,default=100000);a=p.parse_args();main(a.data_dir,a.artifact_dir,a.max_pairs)
