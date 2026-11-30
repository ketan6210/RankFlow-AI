"""Frozen pretrained sentence encoder for article and user-history retrieval."""
from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np

def serialize_article(row,template):
    return template.format(category=row.get("category","") or "",subcategory=row.get("subcategory","") or "",title=row.get("title","") or "",abstract=row.get("abstract","") or "")

def mean_history_embedding(history,article_vectors,history_length=20):
    vectors=[article_vectors[article_id] for article_id in history[-history_length:] if article_id in article_vectors]
    if not vectors:return None
    value=np.mean(vectors,axis=0);norm=np.linalg.norm(value)
    return (value/norm).astype("float32") if norm else None

def build(config_path:Path,data_dir:Path,artifact_dir:Path):
    from sentence_transformers import SentenceTransformer
    config=json.loads(config_path.read_text());started=time.perf_counter();model_started=time.perf_counter();model=SentenceTransformer(config["model_name"]);load_seconds=time.perf_counter()-model_started
    rows=list(csv.DictReader((data_dir/"articles.csv").open(encoding="utf-8")));article_ids=[row["article_id"] for row in rows];texts=[serialize_article(row,config["article_text"]) for row in rows]
    encode_started=time.perf_counter();vectors=model.encode(texts,batch_size=config["batch_size"],show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True);article_seconds=time.perf_counter()-encode_started;vectors=np.asarray(vectors,dtype="float32");lookup={article_id:vector for article_id,vector in zip(article_ids,vectors)}
    user_ids=[];user_vectors=[];user_started=time.perf_counter()
    with (data_dir/"users.csv").open() as handle:
        for row in csv.DictReader(handle):
            vector=mean_history_embedding(row["history"].split(),lookup,config["history_length"])
            if vector is not None:user_ids.append(row["user_id"]);user_vectors.append(vector)
    user_seconds=time.perf_counter()-user_started;artifact_dir.mkdir(parents=True,exist_ok=True);output=Path(config["output"]);output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,article_ids=np.asarray(article_ids),article_vectors=vectors,user_ids=np.asarray(user_ids),user_vectors=np.asarray(user_vectors,dtype="float32"))
    parameter_bytes=sum(parameter.numel()*parameter.element_size() for parameter in model.parameters());metadata={"model_name":config["model_name"],"model_version":config["model_version"],"frozen":True,"fine_tuned":False,"hard_negatives":False,"articles":len(article_ids),"users":len(user_ids),"dimension":int(vectors.shape[1]),"model_load_seconds":load_seconds,"article_embedding_seconds":article_seconds,"user_embedding_seconds":user_seconds,"total_seconds":time.perf_counter()-started,"model_parameter_bytes":parameter_bytes,"embedding_artifact_bytes":output.stat().st_size,"hardware":"Apple CPU/MPS environment; encode backend selected by sentence-transformers","seed":config["seed"]};metadata_path=Path(config["metadata_output"]);metadata_path.parent.mkdir(parents=True,exist_ok=True);metadata_path.write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=Path("configs/retrieval/minilm_frozen.json"));p.add_argument("--data-dir",type=Path,default=Path("data/processed"));p.add_argument("--artifact-dir",type=Path,default=Path("artifacts"));a=p.parse_args();build(a.config,a.data_dir,a.artifact_dir)
