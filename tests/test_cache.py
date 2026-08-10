from src.serving.cache import LRUCache

def test_lru_evicts_oldest():
    cache=LRUCache(maxsize=2);cache.put("a",1);cache.put("b",2);assert cache.get("a")==1;cache.put("c",3)
    assert cache.get("b") is None
    assert cache.get("a")==1
