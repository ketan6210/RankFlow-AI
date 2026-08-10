"""Train LightGBM and neural rankers for the Phase 2 comparison."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.models.portable_gbdt import PortableGBDT

class NeuralRanker(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def feature_matrix(data_dir, artifact_dir, max_rows=300000):
    emb=np.load(artifact_dir/"embeddings.npz"); avec={str(k):v for k,v in zip(emb["article_ids"],emb["article_vectors"])}; uvec={str(k):v for k,v in zip(emb["user_ids"],emb["user_vectors"])}
    articles={r["article_id"]:r for r in csv.DictReader((data_dir/"articles.csv").open())}; histories={r["user_id"]:r["history"].split() for r in csv.DictReader((data_dir/"users.csv").open())}
    popularity=Counter(); recency={}
    with (data_dir/"train_interactions.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["clicked"]=="1": popularity[r["article_id"]]+=1
            recency.setdefault(r["article_id"],len(recency))
    cats=defaultdict(Counter)
    for uid,hist in histories.items():
        for aid in hist:
            if aid in articles: cats[uid][articles[aid]["category"]]+=1
    denom=max(1,len(recency)-1); x=[]; y=[]
    with (data_dir/"train_interactions.csv").open() as handle:
        for r in csv.DictReader(handle):
            aid,uid=r["article_id"],r["user_id"]
            if aid in avec and uid in uvec:
                x.append([float(uvec[uid]@avec[aid]),recency.get(aid,0)/denom,float(cats[uid][articles[aid]["category"]]>0),np.log1p(popularity[aid])]); y.append(float(r["clicked"]))
                if len(x)>=max_rows: break
    return np.asarray(x,dtype="float32"),np.asarray(y,dtype="float32")

def train(data_dir:Path,artifact_dir:Path):
    x,y=feature_matrix(data_dir,artifact_dir); rng=np.random.default_rng(7); order=rng.permutation(len(y)); split=int(.8*len(y)); tr,va=order[:split],order[split:]
    backend="lightgbm"
    try:
        import lightgbm as lgb
        positives=max(1,float(y[tr].sum()));params={"objective":"binary","metric":"binary_logloss","num_leaves":31,"learning_rate":.05,"feature_fraction":.9,"bagging_fraction":.8,"bagging_freq":1,"scale_pos_weight":float((len(tr)-positives)/positives),"verbosity":-1,"seed":7,"num_threads":4}
        booster=lgb.train(params,lgb.Dataset(x[tr],label=y[tr]),num_boost_round=160);booster.save_model(str(artifact_dir/"lightgbm.txt"))
    except (ImportError,OSError,RuntimeError):
        backend="portable_gbdt";portable_train=tr[:100000];booster=PortableGBDT().fit(x[portable_train],y[portable_train],n_estimators=80);booster.save(artifact_dir/"portable_gbdt.json")
    if backend=="lightgbm":
        portable_train=tr[:100000];PortableGBDT().fit(x[portable_train],y[portable_train],n_estimators=80).save(artifact_dir/"portable_gbdt.json")
    mean=x[tr].mean(0); scale=x[tr].std(0)+1e-6; model=NeuralRanker(); torch.manual_seed(7); optimizer=torch.optim.Adam(model.parameters(),lr=2e-3); loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr)-y[tr].sum())/max(1,y[tr].sum())))
    xt=torch.tensor((x[tr]-mean)/scale); yt=torch.tensor(y[tr]); model.train()
    for epoch in range(12):
        permutation=torch.randperm(len(xt)); total=0.0
        for start in range(0,len(xt),2048):
            idx=permutation[start:start+2048]; loss=loss_fn(model(xt[idx]),yt[idx]); optimizer.zero_grad();loss.backward();optimizer.step();total+=loss.item()
        print(f"neural_epoch={epoch+1} loss={total/max(1,len(xt)//2048):.4f}")
    model.eval(); torch.save({"state_dict":model.state_dict(),"mean":mean,"scale":scale},artifact_dir/"neural_ranker.pt")
    with torch.no_grad(): neural_prob=torch.sigmoid(model(torch.tensor((x[va]-mean)/scale))).numpy()
    tree_prob=booster.predict(x[va]) if backend=="lightgbm" else booster.predict_proba(x[va])
    def logloss(p): return float(-(y[va]*np.log(p+1e-7)+(1-y[va])*np.log(1-p+1e-7)).mean())
    report={"validation_rows":len(va),"tree_backend":backend,"tree_logloss":logloss(tree_prob),"neural_logloss":logloss(neural_prob)}
    (artifact_dir/"ranker_comparison.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-dir",type=Path,default=Path("data/processed"));p.add_argument("--artifact-dir",type=Path,default=Path("artifacts"));a=p.parse_args();train(a.data_dir,a.artifact_dir)
