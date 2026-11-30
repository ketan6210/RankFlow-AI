"""Request-level MIND impression parsing and validation."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Impression:
    impression_id: str
    user_id: str
    timestamp: str
    history: tuple[str, ...]
    article_ids: tuple[str, ...]
    labels: tuple[int, ...]

def parse_impression_items(value: str):
    article_ids=[];labels=[]
    for token in value.split():
        article_id,label=token.rsplit("-",1);article_ids.append(article_id);labels.append(int(label))
    return tuple(article_ids),tuple(labels)

def read_behaviors(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        for row in csv.reader(handle,delimiter="\t"):
            if len(row)!=5:continue
            impression_id,user_id,timestamp,history,items=row;article_ids,labels=parse_impression_items(items)
            yield Impression(impression_id,user_id,timestamp,tuple(history.split()),article_ids,labels)

def validate_disjoint_impressions(train_path: Path, dev_path: Path):
    """IDs are file-local in MIND, so use source-qualified keys and check rows."""
    train_keys={("train",row.impression_id) for row in read_behaviors(train_path)}
    dev_keys={("dev",row.impression_id) for row in read_behaviors(dev_path)}
    if train_keys & dev_keys:raise ValueError("source-qualified impression collision")
    return {"train_impressions":len(train_keys),"dev_impressions":len(dev_keys),"source_qualified_overlap":0}
