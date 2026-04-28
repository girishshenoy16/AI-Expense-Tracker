# 🚀 AI Expense Tracker  
### Smart Expense Forecasting & Overspending Risk Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Flask](https://img.shields.io/badge/Flask-Web_App-black)
![Machine Learning](https://img.shields.io/badge/ML-ScikitLearn-orange)
![Pytest](https://img.shields.io/badge/Tests-16_Passed-brightgreen)
![Coverage](https://img.shields.io/badge/Coverage-99%25-success)
![Status](https://img.shields.io/badge/Status-Production_Ready-success)

---

# 📌 Project Overview

AI Expense Tracker is an end-to-end Machine Learning powered web application designed to help users make smarter financial decisions through predictive analytics.

The system enables users to:

✅ Predict likely expense amount  
✅ Detect overspending risk  
✅ Analyze personal spending behavior  
✅ Visualize insights using dashboards  
✅ Use a premium Flask web interface  
✅ Maintain software quality through automated testing

This project simulates how modern fintech platforms use AI for personal finance intelligence. :contentReference[oaicite:0]{index=0}

---

# 🎯 Business Problem Solved

Most people monitor expenses only after spending occurs.

This platform predicts risky spending behavior before it becomes a larger financial issue.

### Example Scenarios

- ₹850 Grocery purchase → Low Risk ✅  
- ₹75,000 Shopping purchase → High Risk ⚠️

---

# 🛠 Tech Stack

| Layer | Tools |
|------|------|
| Frontend | HTML, CSS |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest + Pytest-Cov |

---

# 📸 Application Screenshots

## 🏠 Home Page

![Home Page](screenshots/homepage.png)

---

## 📊 Dashboard

![Dashboard](screenshots/dashboard.png)

---

## 🧾 Prediction Form

![Predict Page](screenshots/predict-page.png)

---

## ✅ Result Page (Low Risk)

![Low Risk](screenshots/result-low.png)

---

## ⚠️ Result Page (High Risk)

![High Risk](screenshots/result-high.png)

---

## 🧪 Tests Passing

![Tests](screenshots/tests-passing.png)

---

## 📈 Model Evaluation

![Metrics](screenshots/model-metrics.png)

---

# 📂 Project Structure

```text
AI-Expense-Tracker/
│── app/
│   ├── __init__.py
│   ├── app.py
│   ├── routes.py
│   ├── templates/
│   └── static/
│
│── data/
│   ├── raw/
│   └── processed/
│
│── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── model_evaluation.py
│   └── main.py
│
│── tests/
│── outputs/
│── screenshots/
│── requirements.txt
│── pytest.ini
│── README.md
│── .gitignore
```

---

# 🤖 Machine Learning Pipeline

## Data Engineering

* Synthetic Data Generation
* Data Cleaning
* Duplicate Removal
* Missing Value Handling
* Date Feature Extraction

## Feature Engineering

* Previous Amount
* Rolling Spend Trends
* User Spend Aggregations
* Category Spend Intelligence
* Overspend Labels

## Models Developed

* Expense Prediction Model (Regression)
* Overspending Risk Model (Classification)

---

# 📊 Model Performance

| Metric    | Score |
| --------- | ----- |
| MAE       | 550   |
| RMSE      | 912   |
| R² Score  | 0.958 |
| Accuracy  | 95.6% |
| Precision | 95.5% |
| Recall    | 85.4% |
| F1 Score  | 0.902 |

---

# 🧪 Testing & Coverage

## Current Results

✅ 16 Automated Tests Passed
✅ Routes Tested
✅ Prediction Logic Tested
✅ Risk Cases Tested
✅ Coverage Reports Enabled
✅ 99% Total Coverage 

---

# ▶ Installation & Setup

## 1️⃣ Clone Repository

```bash
git clone https://github.com/girishshenoy16/AI-Expense-Tracker.git
cd AI-Expense-Tracker
```

---

## 2️⃣ Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
python.exe -m pip install --upgrade pip
pip install -r requirements.txt
```

---

# ▶ How to Run Project (Recommended Order)

## 1️⃣ Generate Dataset

```bash
python src/generate_data.py
```

Creates raw synthetic transaction data.

---

## 2️⃣ Run Full ML Pipeline

```bash
python src/main.py
```

Runs:

* preprocess.py
* eda.py
* feature_engineering.py
* train_models.py
* model_evaluation.py

Creates processed data, trained models, charts, and metrics.

---

## 3️⃣ Launch Flask Web Application

```bash
python -m app.app
```

Open browser:

```text
http://127.0.0.1:5000/
```

---

# 🧪 Testing Commands

## Run All Tests

```bash
pytest
```

## Verbose Mode

```bash
pytest -v
```

## Quiet Mode

```bash
pytest -q
```

## Run Specific Test File

```bash
pytest tests/test_predict_post.py
```

## App Coverage

```bash
pytest --cov=app
```

## Coverage with Missing Lines

```bash
pytest --cov=app --cov-report=term-missing
```

## Full Project Coverage

```bash
pytest --cov=.
```

## HTML Coverage Report

```bash
pytest --cov=app --cov-report=html
```

Open:

```text
htmlcov/index.html
```

---

# 📌 Important Note

`data/` and `models/` folders are excluded from GitHub to keep the repository lightweight.

They can be regenerated anytime using:

```bash
python src/generate_data.py
python src/main.py
```

---

# 💼 Why This Project Stands Out

✅ Real fintech use case
✅ End-to-end ML pipeline
✅ Premium web interface
✅ Predictive analytics + risk detection
✅ 16 automated tests
✅ 99% coverage
✅ Recruiter-friendly documentation

---

# 👨‍💻 Author

**Girish Shenoy**
AI-Driven Data & Business Analyst | Forecasting, Fraud & Revenue Optimization | Business & Decision Intelligence

---

# ⭐ Support This Project

If you found this project useful, give it a star on GitHub ⭐

---