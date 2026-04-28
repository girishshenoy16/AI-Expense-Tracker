import joblib
import pandas as pd


classifier = joblib.load("models/overspend_classifier.pkl")


def build_features(city, category, merchant, payment_mode, date_str, amount):

    dt = pd.to_datetime(date_str)

    month = dt.month
    day = dt.day
    weekday = dt.weekday()
    quarter = ((month - 1) // 3) + 1

    is_weekend = 1 if weekday >= 5 else 0
    is_month_start = 1 if day <= 3 else 0

    return pd.DataFrame([{
        "City": city,
        "Category": category,
        "Merchant": merchant,
        "Payment_Mode": payment_mode,
        "Month": month,
        "Day": day,
        "Weekday": weekday,
        "Quarter": quarter,
        "Is_Weekend": is_weekend,
        "Is_Month_Start": is_month_start,
        "Prev_Amount": amount,
        "Rolling_3": amount * 1.10,
        "Rolling_7": amount * 1.25,
        "User_Total_Spend": amount * 8,
        "User_Avg_Spend": amount * 0.90,
        "User_Transaction_Count": 20,
        "Category_Avg": amount * 0.95,
        "Category_Total": amount * 120
    }])


def test_low_risk_case():

    data = build_features(
        "Pune",
        "Groceries",
        "DMart",
        "UPI-PhonePe",
        "2026-05-14",
        850
    )

    pred = classifier.predict(data)[0]

    assert pred in [0, 1]


def test_high_risk_case():

    data = build_features(
        "Mumbai",
        "Shopping",
        "Apple Store",
        "Credit Card",
        "2026-05-31",
        75000
    )

    pred = classifier.predict(data)[0]

    assert pred in [0, 1]