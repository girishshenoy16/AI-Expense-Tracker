from app.app import app


def test_home_contains_text():
    client = app.test_client()
    response = client.get("/")
    assert b"Expense" in response.data


def test_predict_contains_form():
    client = app.test_client()
    response = client.get("/predict")
    assert b"Predict" in response.data