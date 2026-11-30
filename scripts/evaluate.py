"""Config-driven entry point for mutually explicit evaluation tracks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from src.eval.full_catalog import evaluate as evaluate_full_catalog
from src.eval.official_mind import evaluate as evaluate_official

def main(config_path:Path):
    config=json.loads(config_path.read_text());mode=config.get("evaluation_mode")
    if mode=="official_mind":evaluate_official(Path(config["behaviors"]),Path(config["output"]),config.get("max_impressions"))
    elif mode=="chronological_full_catalog":evaluate_full_catalog(Path(config["interactions"]),Path(config["output"]),config.get("max_users",2000),config.get("candidate_count",200))
    else:raise ValueError(f"Unsupported evaluation_mode: {mode}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);a=p.parse_args();main(a.config)
