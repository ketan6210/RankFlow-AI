import numpy as np
from src.models.pretrained_retrieval import mean_history_embedding,serialize_article

def test_article_serialization_contains_all_fields():
    row={"category":"sports","subcategory":"nfl","title":"A title","abstract":"A summary"}
    text=serialize_article(row,"[CATEGORY] {category} [SUBCATEGORY] {subcategory} [TITLE] {title} [ABSTRACT] {abstract}")
    assert text=="[CATEGORY] sports [SUBCATEGORY] nfl [TITLE] A title [ABSTRACT] A summary"

def test_history_embedding_normalized_and_recent():
    vectors={"a":np.array([1.,0.]),"b":np.array([0.,1.]),"c":np.array([0.,2.])}
    result=mean_history_embedding(["a","b","c"],vectors,history_length=2)
    assert np.allclose(result,[0.,1.])
    assert np.isclose(np.linalg.norm(result),1)

def test_empty_history_returns_none():
    assert mean_history_embedding([],{}) is None
