from app.app import app


def test_dashboard_has_metrics():

    client = app.test_client()

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"Total Spend" in response.data
    assert b"Average Spend" in response.data


def test_dashboard_has_users_transactions():

    client = app.test_client()

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"Users" in response.data
    assert b"Transactions" in response.data