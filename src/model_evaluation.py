# ==========================================================
# src/model_evaluation.py
# PROFESSIONAL TEST-DATA ONLY MODEL EVALUATION
# Expense Tracker AI Project
# ==========================================================

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)

# ==========================================================
# SETTINGS
# ==========================================================
sns.set_style("whitegrid")

# ==========================================================
# PATHS
# ==========================================================
DATA_FILE = "data/features/final_features.csv"

REG_MODEL = "models/expense_regressor.pkl"
CLS_MODEL = "models/overspend_classifier.pkl"

OUTPUT_DIR = "outputs"
CHART_DIR = "outputs/charts"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_csv(DATA_FILE)

# ==========================================================
# FEATURES
# ==========================================================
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

# ==========================================================
# LOAD MODELS
# ==========================================================
regressor = joblib.load(REG_MODEL)
classifier = joblib.load(CLS_MODEL)

# ==========================================================
# ==========================================================
# REGRESSION EVALUATION (TEST DATA ONLY)
# ==========================================================
# ==========================================================
y_reg = df["Amount"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg,
    test_size=0.20,
    random_state=42
)

pred_reg = regressor.predict(X_test_reg)

mae = mean_absolute_error(y_test_reg, pred_reg)
mse = mean_squared_error(y_test_reg, pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_reg, pred_reg)
mape = np.mean(np.abs((y_test_reg - pred_reg) / y_test_reg)) * 100

print("=" * 60)
print("REGRESSION TEST RESULTS")
print("=" * 60)
print("MAE   :", round(mae, 2))
print("RMSE  :", round(rmse, 2))
print("R2    :", round(r2, 4))
print("MAPE% :", round(mape, 2))

# ----------------------------------------------------------
# Chart 1: Actual vs Predicted
# ----------------------------------------------------------
plt.figure(figsize=(10,6))
plt.scatter(y_test_reg, pred_reg, alpha=0.6)
plt.xlabel("Actual Amount")
plt.ylabel("Predicted Amount")
plt.title("Regression: Actual vs Predicted")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/reg_actual_vs_predicted.png")
plt.close()

# ----------------------------------------------------------
# Chart 2: Residual Plot
# ----------------------------------------------------------
residuals = y_test_reg - pred_reg

plt.figure(figsize=(10,6))
plt.scatter(pred_reg, residuals, alpha=0.6)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Amount")
plt.ylabel("Residual")
plt.title("Regression Residual Plot")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/reg_residual_plot.png")
plt.close()

# ==========================================================
# ==========================================================
# CLASSIFICATION EVALUATION (TEST DATA ONLY)
# ==========================================================
# ==========================================================
y_cls = df["Overspend_Label"]

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X, y_cls,
    test_size=0.20,
    random_state=42,
    stratify=y_cls
)

pred_cls = classifier.predict(X_test_cls)
proba_cls = classifier.predict_proba(X_test_cls)[:, 1]

acc = accuracy_score(y_test_cls, pred_cls)
prec = precision_score(y_test_cls, pred_cls)
rec = recall_score(y_test_cls, pred_cls)
f1 = f1_score(y_test_cls, pred_cls)

cm = confusion_matrix(y_test_cls, pred_cls)

print("\n" + "=" * 60)
print("CLASSIFICATION TEST RESULTS")
print("=" * 60)
print("Accuracy :", round(acc, 4))
print("Precision:", round(prec, 4))
print("Recall   :", round(rec, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test_cls, pred_cls))

# ----------------------------------------------------------
# Chart 3: Confusion Matrix
# ----------------------------------------------------------
plt.figure(figsize=(7,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Overspend"],
    yticklabels=["Normal", "Overspend"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/cls_confusion_matrix.png")
plt.close()

# ----------------------------------------------------------
# Chart 4: ROC Curve
# ----------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test_cls, proba_cls)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/cls_roc_curve.png")
plt.close()

# ----------------------------------------------------------
# Chart 5: Precision Recall Curve
# ----------------------------------------------------------
precision_vals, recall_vals, _ = precision_recall_curve(
    y_test_cls, proba_cls
)

plt.figure(figsize=(8,6))
plt.plot(recall_vals, precision_vals)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision Recall Curve")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/cls_pr_curve.png")
plt.close()

# ----------------------------------------------------------
# Chart 6: Metric Bar Chart
# ----------------------------------------------------------
metrics = {
    "Accuracy": acc,
    "Precision": prec,
    "Recall": rec,
    "F1 Score": f1
}

plt.figure(figsize=(8,5))
plt.bar(metrics.keys(), metrics.values())
plt.ylim(0,1)
plt.title("Classification Metrics")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/cls_metrics_bar.png")
plt.close()

# ==========================================================
# SAVE METRICS CSV
# ==========================================================
results = pd.DataFrame({
    "Metric": [
        "MAE", "RMSE", "R2", "MAPE",
        "Accuracy", "Precision",
        "Recall", "F1 Score", "ROC_AUC"
    ],
    "Value": [
        round(mae,2),
        round(rmse,2),
        round(r2,4),
        round(mape,2),
        round(acc,4),
        round(prec,4),
        round(rec,4),
        round(f1,4),
        round(roc_auc,4)
    ]
})

results.to_csv(
    f"{OUTPUT_DIR}/test_model_metrics.csv",
    index=False
)

print("\nSaved Metrics: outputs/test_model_metrics.csv")
print("Saved Charts:")
print("- reg_actual_vs_predicted.png")
print("- reg_residual_plot.png")
print("- cls_confusion_matrix.png")
print("- cls_roc_curve.png")
print("- cls_pr_curve.png")
print("- cls_metrics_bar.png")
print("=" * 60)