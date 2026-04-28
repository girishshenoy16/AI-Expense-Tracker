import os
import pandas as pd
import joblib

from flask import (
    render_template,
    request,
    send_from_directory
)


def register_routes(app):

    # --------------------------------------------------
    # ROOT DIRECTORY
    # --------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))

    # --------------------------------------------------
    # PATHS
    # --------------------------------------------------
    DATA_PATH = os.path.join(
        BASE_DIR,
        "data",
        "features",
        "final_features.csv"
    )

    OUTPUT_PATH = os.path.join(
        BASE_DIR,
        "outputs"
    )

    REG_MODEL_PATH = os.path.join(
        BASE_DIR,
        "models",
        "expense_regressor.pkl"
    )

    CLS_MODEL_PATH = os.path.join(
        BASE_DIR,
        "models",
        "overspend_classifier.pkl"
    )

    # --------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------
    regressor = joblib.load(REG_MODEL_PATH)
    classifier = joblib.load(CLS_MODEL_PATH)

    # --------------------------------------------------
    # SERVE OUTPUT FILES
    # --------------------------------------------------
    @app.route("/outputs/<path:folder>/<path:filename>")
    def output_files(folder, filename):
        return send_from_directory(
            os.path.join(OUTPUT_PATH, folder),
            filename
        )

    # --------------------------------------------------
    # HOME
    # --------------------------------------------------
    @app.route("/")
    def home():
        return render_template("index.html")

    # --------------------------------------------------
    # DASHBOARD
    # --------------------------------------------------
    @app.route("/dashboard")
    def dashboard():

        df = pd.read_csv(DATA_PATH)

        total = round(df["Amount"].sum(), 2)
        avg = round(df["Amount"].mean(), 2)
        users = df["User_ID"].nunique()
        txns = len(df)

        return render_template(
            "dashboard.html",
            total=total,
            avg=avg,
            users=users,
            txns=txns
        )

    # --------------------------------------------------
    # PREDICT
    # --------------------------------------------------
    @app.route("/predict", methods=["GET", "POST"])
    def predict():

        if request.method == "POST":

            # ----------------------------------------
            # USER INPUTS
            # ----------------------------------------
            city = request.form["City"]
            category = request.form["Category"]
            merchant = request.form["Merchant"]
            payment_mode = request.form["Payment_Mode"]
            date_value = request.form["Date"]
            amount = float(request.form["Amount"])

            # ----------------------------------------
            # DATE FEATURES
            # ----------------------------------------
            dt = pd.to_datetime(date_value)

            month = dt.month
            day = dt.day
            weekday = dt.weekday()
            quarter = ((month - 1) // 3) + 1

            is_weekend = 1 if weekday >= 5 else 0
            is_month_start = 1 if day <= 3 else 0

            # ----------------------------------------
            # DYNAMIC SMART FEATURES
            # ----------------------------------------
            prev_amount = amount
            rolling_3 = amount * 1.10
            rolling_7 = amount * 1.25

            user_total_spend = amount * 8
            user_avg_spend = amount * 0.90
            txn_count = 20

            category_avg = amount * 0.95
            category_total = amount * 120

            # ----------------------------------------
            # MODEL INPUT
            # ----------------------------------------
            data = pd.DataFrame([{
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
                "Prev_Amount": prev_amount,
                "Rolling_3": rolling_3,
                "Rolling_7": rolling_7,
                "User_Total_Spend": user_total_spend,
                "User_Avg_Spend": user_avg_spend,
                "User_Transaction_Count": txn_count,
                "Category_Avg": category_avg,
                "Category_Total": category_total
            }])

            # ----------------------------------------
            # PREDICTIONS
            # ----------------------------------------
            predicted_amount = regressor.predict(data)[0]
            risk_pred = classifier.predict(data)[0]

            risk = "High ⚠️" if risk_pred == 1 else "Low ✅"

            return render_template(
                "result.html",
                amount=round(predicted_amount, 2),
                risk=risk
            )

        return render_template("predict.html")