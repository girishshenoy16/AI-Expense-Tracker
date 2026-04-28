import joblib
import pandas as pd


def test_models_load():

    regressor = joblib.load("models/expense_regressor.pkl")
    classifier = joblib.load("models/overspend_classifier.pkl")

    assert regressor is not None
    assert classifier is not None


def test_prediction_runs():

    regressor = joblib.load("models/expense_regressor.pkl")

    data = pd.DataFrame([{
        "City": "Pune",
        "Category": "Groceries",
        "Merchant": "DMart",
        "Payment_Mode": "UPI-PhonePe",
        "Month": 5,
        "Day": 14,
        "Weekday": 2,
        "Quarter": 2,
        "Is_Weekend": 0,
        "Is_Month_Start": 0,
        "Prev_Amount": 850,
        "Rolling_3": 900,
        "Rolling_7": 1000,
        "User_Total_Spend": 15000,
        "User_Avg_Spend": 750,
        "User_Transaction_Count": 20,
        "Category_Avg": 800,
        "Category_Total": 100000
    }])

    pred = regressor.predict(data)[0]

    assert pred > 0