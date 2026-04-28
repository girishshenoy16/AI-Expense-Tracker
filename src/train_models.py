import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# -------------------------------------------------
# Paths
# -------------------------------------------------
INPUT_FILE = "data/features/final_features.csv"

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------------------------
# Load Data
# -------------------------------------------------
df = pd.read_csv(INPUT_FILE)

# -------------------------------------------------
# Feature Columns
# -------------------------------------------------
feature_cols = [
    "City",
    "Category",
    "Merchant",
    "Payment_Mode",
    "Month",
    "Day",
    "Weekday",
    "Quarter",
    "Is_Weekend",
    "Is_Month_Start",
    "Prev_Amount",
    "Rolling_3",
    "Rolling_7",
    "User_Total_Spend",
    "User_Avg_Spend",
    "User_Transaction_Count",
    "Category_Avg",
    "Category_Total"
]

X = df[feature_cols]

# -------------------------------------------------
# Preprocessor
# -------------------------------------------------
cat_cols = [
    "City",
    "Category",
    "Merchant",
    "Payment_Mode"
]

num_cols = [col for col in feature_cols if col not in cat_cols]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols)
])

# =================================================
# MODEL 1 : REGRESSION
# =================================================
y_reg = df["Amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.20, random_state=42
)

regressor = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ))
])

regressor.fit(X_train, y_train)

pred_reg = regressor.predict(X_test)

mse = mean_squared_error(y_test, pred_reg)
mae = mean_absolute_error(y_test, pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred_reg)

print("=" * 60)
print("REGRESSION RESULTS")
print("=" * 60)
print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("R2  :", round(r2,4))

joblib.dump(
    regressor,
    f"{MODEL_DIR}/expense_regressor.pkl"
)

# =================================================
# MODEL 2 : CLASSIFICATION
# =================================================
y_cls = df["Overspend_Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cls,
    test_size=0.20,
    random_state=42,
    stratify=y_cls
)

classifier = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ))
])

classifier.fit(X_train, y_train)

pred_cls = classifier.predict(X_test)

acc = accuracy_score(y_test, pred_cls)
prec = precision_score(y_test, pred_cls)
rec = recall_score(y_test, pred_cls)
f1 = f1_score(y_test, pred_cls)

print("\n" + "=" * 60)
print("CLASSIFICATION RESULTS")
print("=" * 60)
print("Accuracy :", round(acc,4))
print("Precision:", round(prec,4))
print("Recall   :", round(rec,4))
print("F1 Score :", round(f1,4))

print("\nClassification Report:")
print(classification_report(y_test, pred_cls))

joblib.dump(
    classifier,
    f"{MODEL_DIR}/overspend_classifier.pkl"
)

print("\nModels Saved Successfully")