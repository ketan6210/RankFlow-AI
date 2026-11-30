import pytest
from src.eval.metrics import auc,ndcg_labels_at_k,reciprocal_rank

def test_perfect_impression_metrics():
    labels=[0,1,0];scores=[.1,.9,.2]
    order=sorted(range(3),key=lambda i:scores[i],reverse=True);ranked=[labels[i] for i in order]
    assert auc(labels,scores)==1
    assert reciprocal_rank(ranked)==1
    assert ndcg_labels_at_k(ranked,5)==1

def test_auc_ties_and_one_class():
    assert auc([0,1],[.5,.5])==.5
    assert auc([1,1],[.2,.3]) is None

def test_metric_input_lengths_must_match():
    with pytest.raises(ValueError):auc([1],[.2,.3])
