"""SQLite-backed anonymous application users and interaction events."""
from __future__ import annotations
import json,sqlite3,uuid
from datetime import datetime,timezone
from pathlib import Path

def now():return datetime.now(timezone.utc).isoformat()

class OnlineUserStore:
    def __init__(self,path:Path):self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self._initialize()
    def connect(self):
        connection=sqlite3.connect(self.path);connection.row_factory=sqlite3.Row;return connection
    def _initialize(self):
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, interests TEXT NOT NULL DEFAULT '[]', searches TEXT NOT NULL DEFAULT '[]', clicks TEXT NOT NULL DEFAULT '[]')")
            db.execute("CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL, article_id TEXT, event_type TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}', timestamp TEXT NOT NULL)")
    def create(self):
        user_id=str(uuid.uuid4());timestamp=now()
        with self.connect() as db:db.execute("INSERT INTO users(user_id,created_at,updated_at) VALUES(?,?,?)",(user_id,timestamp,timestamp))
        return self.get(user_id)
    def get(self,user_id):
        with self.connect() as db:row=db.execute("SELECT * FROM users WHERE user_id=?",(user_id,)).fetchone()
        if not row:return None
        return {"user_id":row["user_id"],"created_at":row["created_at"],"updated_at":row["updated_at"],"selected_interests":json.loads(row["interests"]),"search_history":json.loads(row["searches"]),"clicked_article_ids":json.loads(row["clicks"])}
    def set_interests(self,user_id,interests):return self._update(user_id,"interests",list(dict.fromkeys(interests)))
    def add_search(self,user_id,query):
        user=self.require(user_id);searches=(user["search_history"]+[query])[-20:];self._update(user_id,"searches",searches);self.event(user_id,user_id,None,"SEARCH",{"query":query});return self.get(user_id)
    def add_click(self,user_id,session_id,article_id):
        user=self.require(user_id);clicks=(user["clicked_article_ids"]+[article_id])[-100:];self._update(user_id,"clicks",clicks);self.event(user_id,session_id,article_id,"ARTICLE_CLICK",{});return self.get(user_id)
    def reset(self,user_id):
        self.require(user_id)
        with self.connect() as db:db.execute("UPDATE users SET interests='[]', searches='[]', clicks='[]', updated_at=? WHERE user_id=?",(now(),user_id))
        return self.get(user_id)
    def event(self,user_id,session_id,article_id,event_type,payload):
        with self.connect() as db:db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",(str(uuid.uuid4()),user_id,session_id,article_id,event_type,json.dumps(payload),now()))
    def event_count(self,user_id,event_type=None):
        with self.connect() as db:
            if event_type:return db.execute("SELECT COUNT(*) FROM events WHERE user_id=? AND event_type=?",(user_id,event_type)).fetchone()[0]
            return db.execute("SELECT COUNT(*) FROM events WHERE user_id=?",(user_id,)).fetchone()[0]
    def require(self,user_id):
        user=self.get(user_id)
        if not user:raise KeyError(user_id)
        return user
    def _update(self,user_id,column,value):
        if column not in {"interests","searches","clicks"}:raise ValueError(column)
        self.require(user_id)
        with self.connect() as db:db.execute(f"UPDATE users SET {column}=?,updated_at=? WHERE user_id=?",(json.dumps(value),now(),user_id))
        return self.get(user_id)
