from app.app import app


def test_home_page():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200


def test_dashboard_page():
    client = app.test_client()
    response = client.get("/dashboard")
    assert response.status_code == 200


def test_predict_page():
    client = app.test_client()
    response = client.get("/predict")
    assert response.status_code == 200