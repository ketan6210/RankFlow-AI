"""Compare train-time feature statistics with simulated live traffic."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from src.serving.api import Engine

engine=Engine();baseline=json.loads(Path("artifacts/ranker.json").read_text());mean=np.asarray(baseline["mean"]);scale=np.asarray(baseline["scale"]);rows=[]
for uid in list(engine.user_vectors)[:500]:
    history=engine.histories.get(uid,[]);cats={engine.articles[x]["category"] for x in history if x in engine.articles}
    for aid,score in engine.index.search(engine.user_vectors[uid],20):rows.append([score,engine.recency.get(aid,0)/engine.recency_denominator,float(engine.articles[aid]["category"] in cats),np.log1p(engine.popularity[aid])])
live=np.asarray(rows);shift=np.abs((live.mean(0)-mean)/scale);names=baseline["features"];result={"samples":len(live),"features":{name:{"train_mean":float(mean[i]),"live_mean":float(live.mean(0)[i]),"standardized_mean_shift":float(shift[i]),"drift":bool(shift[i]>.5)} for i,name in enumerate(names)},"alert":bool(np.any(shift>.5))}
Path("artifacts/drift.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
