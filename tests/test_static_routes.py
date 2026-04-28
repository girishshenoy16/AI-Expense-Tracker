from app.app import app


def test_home_page_content():

    client = app.test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert b"Expense" in response.data


def test_predict_page_has_amount_field():

    client = app.test_client()

    response = client.get("/predict")

    assert response.status_code == 200
    assert b"Amount" in response.data


def test_invalid_output_file_route():

    client = app.test_client()

    response = client.get("/outputs/charts/file-does-not-exist.png")

    assert response.status_code in [404, 500]