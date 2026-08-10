"""Lightweight batch/real-time feature-store boundary."""
from __future__ import annotations
from collections import Counter
from threading import Lock

class FeatureStore:
    def __init__(self,popularity,recency): self.batch_popularity=popularity;self.batch_recency=recency;self.sessions={};self.lock=Lock()
    def set_recent_clicks(self,user_id,article_ids):
        with self.lock:self.sessions[user_id]=list(article_ids)[-3:]
    def history(self,user_id,batch_history):
        with self.lock:return list(batch_history)+self.sessions.get(user_id,[])
    def describe(self): return {"batch_features":["article_popularity","article_recency"],"real_time_features":["last_3_session_clicks"],"active_sessions":len(self.sessions)}
