"""Thread-safe in-memory LRU cache for recommendation responses."""
from __future__ import annotations
from collections import OrderedDict
from threading import Lock

class LRUCache:
    def __init__(self,maxsize=2048): self.maxsize=maxsize;self.data=OrderedDict();self.lock=Lock();self.hits=0;self.misses=0
    def get(self,key):
        with self.lock:
            if key not in self.data: self.misses+=1;return None
            self.data.move_to_end(key);self.hits+=1;return self.data[key]
    def put(self,key,value):
        with self.lock:
            self.data[key]=value;self.data.move_to_end(key)
            if len(self.data)>self.maxsize:self.data.popitem(last=False)
    def stats(self):
        with self.lock:return {"items":len(self.data),"hits":self.hits,"misses":self.misses,"hit_rate":self.hits/max(1,self.hits+self.misses)}
