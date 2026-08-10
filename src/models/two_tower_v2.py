"""Retrieval v2: continue training with mined hard negatives."""
from __future__ import annotations
import argparse,csv,json,re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from src.models.two_tower import TwoTower,TOKEN

class Triples(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return self.rows[i]
def flatten(items):
    offsets=[];tokens=[]
    for item in items:offsets.append(len(tokens));tokens.extend(item)
    return torch.tensor(tokens),torch.tensor(offsets)
def collate(rows):
    users,pos,neg=zip(*rows);return *flatten(users),*flatten(pos),*flatten(neg)

def train(data_dir:Path,artifact_dir:Path,epochs:int,max_pairs:int):
    checkpoint=torch.load(artifact_dir/"two_tower.pt",weights_only=False);vocab=checkpoint["vocab"];dim=checkpoint["dim"];model=TwoTower(len(vocab),dim);model.load_state_dict(checkpoint["state_dict"])
    articles=list(csv.DictReader((data_dir/"articles.csv").open()));texts={r["article_id"]:f'{r["category"]} {r["subcategory"]} {r["title"]} {r["abstract"]}' for r in articles};encoded={aid:[vocab.get(t,0) for t in TOKEN.findall(text.lower())][:80] or [0] for aid,text in texts.items()};histories={r["user_id"]:r["history"].split() for r in csv.DictReader((data_dir/"users.csv").open())}
    hard=json.loads((artifact_dir/"hard_negatives.json").read_text())
    rows=[]
    with (data_dir/"train_interactions.csv").open() as handle:
        for r in csv.DictReader(handle):
            uid,aid=r["user_id"],r["article_id"]
            if r["clicked"]=="1" and aid in encoded and hard.get(uid) in encoded:
                user=[token for old in histories.get(uid,[])[-20:] if old in encoded for token in encoded[old][:30]]
                if user:rows.append((user[:400],encoded[aid],encoded[hard[uid]]))
                if len(rows)>=max_pairs:break
    optimizer=torch.optim.Adam(model.parameters(),lr=7e-4);loader=DataLoader(Triples(rows),batch_size=128,shuffle=True,collate_fn=collate);model.train();torch.manual_seed(17)
    for epoch in range(epochs):
        total=0.0
        for ut,uo,pt,po,nt,no in loader:
            users=nn.functional.normalize(model.user_embedding(ut,uo),dim=1);pos=nn.functional.normalize(model.article_embedding(pt,po),dim=1);neg=nn.functional.normalize(model.article_embedding(nt,no),dim=1);inbatch=nn.functional.cross_entropy(users@pos.T/.07,torch.arange(len(users)));triplet=torch.relu(.15-(users*pos).sum(1)+(users*neg).sum(1)).mean();loss=inbatch+.5*triplet;optimizer.zero_grad();loss.backward();optimizer.step();total+=loss.item()
        print(f"v2_epoch={epoch+1} loss={total/len(loader):.4f}")
    model.eval()
    def embed(token_lists,tower):
        out=[]
        for start in range(0,len(token_lists),512):
            tokens,offsets=flatten(token_lists[start:start+512])
            with torch.no_grad():out.append(nn.functional.normalize(tower(tokens,offsets),dim=1).numpy())
        return np.concatenate(out)
    article_ids=list(encoded);article_vectors=embed([encoded[x] for x in article_ids],model.article_embedding);user_ids=[];user_tokens=[]
    for uid,history in histories.items():
        tokens=[token for aid in history[-20:] if aid in encoded for token in encoded[aid][:30]]
        if tokens:user_ids.append(uid);user_tokens.append(tokens[:400])
    user_vectors=embed(user_tokens,model.user_embedding);torch.save({"state_dict":model.state_dict(),"vocab":vocab,"dim":dim},artifact_dir/"two_tower_v2.pt");np.savez_compressed(artifact_dir/"embeddings_v2.npz",article_ids=np.array(article_ids),article_vectors=article_vectors,user_ids=np.array(user_ids),user_vectors=user_vectors);(artifact_dir/"retrieval_v2_training.json").write_text(json.dumps({"hard_negative_pairs":len(rows),"epochs":epochs},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-dir",type=Path,default=Path("data/processed"));p.add_argument("--artifact-dir",type=Path,default=Path("artifacts"));p.add_argument("--epochs",type=int,default=3);p.add_argument("--max-pairs",type=int,default=100000);a=p.parse_args();train(a.data_dir,a.artifact_dir,a.epochs,a.max_pairs)
