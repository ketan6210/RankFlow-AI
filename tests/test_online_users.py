from src.serving.online_users import OnlineUserStore

def test_new_and_returning_user(tmp_path):
    store=OnlineUserStore(tmp_path/"users.db");user=store.create()
    assert user["selected_interests"]==[]
    assert store.get(user["user_id"])["user_id"]==user["user_id"]

def test_interests_search_click_and_reset(tmp_path):
    store=OnlineUserStore(tmp_path/"users.db");user=store.create();uid=user["user_id"]
    store.set_interests(uid,["sports","technology"]);store.add_search(uid,"NBA");store.add_click(uid,uid,"N1");updated=store.get(uid)
    assert updated["selected_interests"]==["sports","technology"]
    assert updated["search_history"]==["NBA"]
    assert updated["clicked_article_ids"]==["N1"]
    assert store.event_count(uid,"SEARCH")==1 and store.event_count(uid,"ARTICLE_CLICK")==1
    assert store.reset(uid)["clicked_article_ids"]==[]

def test_recent_clicks_are_bounded(tmp_path):
    store=OnlineUserStore(tmp_path/"users.db");uid=store.create()["user_id"]
    for index in range(105):store.add_click(uid,uid,f"N{index}")
    clicks=store.get(uid)["clicked_article_ids"]
    assert len(clicks)==100 and clicks[0]=="N5"
