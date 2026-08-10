"""Information-retrieval metrics used by the Phase 2 evaluator."""
from __future__ import annotations
import math

def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / max(1, len(set(relevant)))
def hit_rate_at_k(ranked, relevant, k):
    return float(bool(set(ranked[:k]) & set(relevant)))
def ndcg_at_k(ranked, relevant, k):
    relevant = set(relevant)
    dcg = sum((1 / math.log2(i + 2)) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0
def average_precision_at_k(ranked, relevant, k):
    relevant = set(relevant); hits = 0; total = 0.0
    for i, item in enumerate(ranked[:k], 1):
        if item in relevant: hits += 1; total += hits / i
    return total / max(1, min(k, len(relevant)))
