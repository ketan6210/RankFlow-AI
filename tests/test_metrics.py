from src.eval.metrics import average_precision_at_k, hit_rate_at_k, ndcg_at_k, recall_at_k

def test_metrics_known_ranking():
    ranked = ["a", "b", "c"]
    relevant = {"b", "c"}
    assert recall_at_k(ranked, relevant, 2) == .5
    assert hit_rate_at_k(ranked, relevant, 1) == 0
    assert average_precision_at_k(ranked, relevant, 3) > 0
    assert 0 < ndcg_at_k(ranked, relevant, 3) < 1
