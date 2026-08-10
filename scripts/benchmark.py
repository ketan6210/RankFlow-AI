"""Concurrent in-process serving benchmark with p50/p95/p99 latency."""
from __future__ import annotations
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from src.serving.api import Engine

def main(requests,concurrency):
    engine=Engine();users=list(engine.user_vectors)[:max(100,concurrency)];
    def call(i):
        started=time.perf_counter();engine.recommend(users[i%len(users)],10);return (time.perf_counter()-started)*1000
    with ThreadPoolExecutor(max_workers=concurrency) as pool:latencies=list(pool.map(call,range(requests)))
    result={"requests":requests,"concurrency":concurrency,"p50_ms":float(np.percentile(latencies,50)),"p95_ms":float(np.percentile(latencies,95)),"p99_ms":float(np.percentile(latencies,99)),"throughput_rps":requests/(sum(latencies)/1000/concurrency),"cache":engine.cache.stats()}
    Path("artifacts/benchmark.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--requests",type=int,default=1000);p.add_argument("--concurrency",type=int,default=20);a=p.parse_args();main(a.requests,a.concurrency)
