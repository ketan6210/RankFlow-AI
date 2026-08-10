import numpy as np
from src.retrieval.faiss_index import ArticleIndex
def test_nearest_article():
    index = ArticleIndex(["a", "b"], np.array([[1, 0], [0, 1]], dtype="float32"))
    assert index.search(np.array([.9, .1]), 1)[0][0] == "a"
