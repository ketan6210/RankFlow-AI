"""Information-retrieval metrics used by the Phase 2 evaluator."""
from __future__ import annotations
import math

def auc(labels, scores):
    """Binary AUC with average ranks for ties; returns None for one-class groups."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    positives = sum(int(x) for x in labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and scores[order[end]] == scores[order[cursor]]:
            end += 1
        average_rank = (cursor + 1 + end) / 2
        rank_sum += average_rank * sum(int(labels[order[i]]) for i in range(cursor, end))
        cursor = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)

def reciprocal_rank(ranked_labels):
    return next((1.0 / rank for rank, label in enumerate(ranked_labels, 1) if label), 0.0)

def ndcg_labels_at_k(ranked_labels, k):
    dcg = sum(float(label) / math.log2(index + 2) for index, label in enumerate(ranked_labels[:k]))
    ideal = sorted((float(x) for x in ranked_labels), reverse=True)[:k]
    idcg = sum(label / math.log2(index + 2) for index, label in enumerate(ideal))
    return dcg / idcg if idcg else 0.0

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
