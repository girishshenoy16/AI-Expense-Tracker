from app.app import app


def test_predict_post_low_case():

    client = app.test_client()

    response = client.post(
        "/predict",
        data={
            "City": "Pune",
            "Category": "Groceries",
            "Merchant": "DMart",
            "Payment_Mode": "UPI-PhonePe",
            "Date": "2026-05-14",
            "Amount": "850"
        }
    )

    assert response.status_code == 200
    assert b"Prediction Result" in response.data


def test_predict_post_high_case():

    client = app.test_client()

    response = client.post(
        "/predict",
        data={
            "City": "Mumbai",
            "Category": "Shopping",
            "Merchant": "Apple Store",
            "Payment_Mode": "Credit Card",
            "Date": "2026-05-31",
            "Amount": "75000"
        }
    )

    assert response.status_code == 200
    assert b"Prediction Result" in response.data