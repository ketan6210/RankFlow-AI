from fastapi.testclient import TestClient
from src.serving.api import app

def test_interactive_flow_and_clicked_exclusion():
    with TestClient(app) as client:
        user=client.post('/api/users/session').json();uid=user['user_id']
        categories=client.get('/api/categories').json()['categories'];assert categories
        assert client.post(f'/api/users/{uid}/interests',json={'interests':[categories[0]]}).status_code==200
        first=client.get(f'/api/users/{uid}/recommendations').json()['recommendations'];assert len(first)==10
        clicked=first[0]['article_id'];response=client.post('/api/interactions',json={'user_id':uid,'session_id':uid,'article_id':clicked,'event_type':'ARTICLE_CLICK'});assert response.status_code==200
        refreshed=response.json()['recommendations'];assert clicked not in {row['article_id'] for row in refreshed}
        assert client.get(f'/article/{clicked}').status_code==200

def test_search_is_signal_and_playground_remains_available():
    with TestClient(app) as client:
        uid=client.post('/api/users/session').json()['user_id'];result=client.post('/api/search',json={'user_id':uid,'query':'NBA','limit':5})
        assert result.status_code==200 and len(result.json()['results'])<=5
        assert client.get(f'/api/users/{uid}').json()['search_history']==['NBA']
        assert client.get('/ml-playground').status_code==200
