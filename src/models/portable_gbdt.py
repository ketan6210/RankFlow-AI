"""Dependency-light boosted tree model for cross-runtime evaluation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

class PortableGBDT:
    def __init__(self, trees=None, base=0.0, learning_rate=.08): self.trees=trees or [];self.base=base;self.learning_rate=learning_rate
    def fit(self,x,y,n_estimators=80):
        rate=np.clip(y.mean(),1e-5,1-1e-5);self.base=float(np.log(rate/(1-rate)));pred=np.full(len(y),self.base);quantiles=np.linspace(.05,.95,19)
        for _ in range(n_estimators):
            p=1/(1+np.exp(-np.clip(pred,-30,30)));g=y-p;h=p*(1-p);best=None
            for feature in range(x.shape[1]):
                for threshold in np.unique(np.quantile(x[:,feature],quantiles)):
                    left=x[:,feature]<=threshold
                    if left.sum()<50 or (~left).sum()<50: continue
                    lv=float(g[left].sum()/(h[left].sum()+2));rv=float(g[~left].sum()/(h[~left].sum()+2));gain=float(g[left].sum()*lv+g[~left].sum()*rv)
                    if best is None or gain>best[0]: best=(gain,feature,float(threshold),lv,rv)
            if best is None: break
            _,feature,threshold,lv,rv=best;self.trees.append([feature,threshold,lv,rv]);pred+=self.learning_rate*np.where(x[:,feature]<=threshold,lv,rv)
        return self
    def predict_proba(self,x):
        pred=np.full(len(x),self.base)
        for feature,threshold,lv,rv in self.trees: pred+=self.learning_rate*np.where(x[:,int(feature)]<=threshold,lv,rv)
        return 1/(1+np.exp(-np.clip(pred,-30,30)))
    def save(self,path): Path(path).write_text(json.dumps({"base":self.base,"learning_rate":self.learning_rate,"trees":self.trees}))
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text());return cls(d["trees"],d["base"],d["learning_rate"])
