import pandas as pd
import numpy as np
import os

# -----------------------------------
# Paths
# -----------------------------------
INPUT_FILE = "data/processed/cleaned_expenses.csv"

OUTPUT_DIR = "data/features"
OUTPUT_FILE = f"{OUTPUT_DIR}/final_features.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------
# Load Data
# -----------------------------------
df = pd.read_csv(INPUT_FILE)

df["Date"] = pd.to_datetime(df["Date"])

# -----------------------------------
# Sort Data
# -----------------------------------
df = df.sort_values(["User_ID", "Date"]).reset_index(drop=True)

# -----------------------------------
# TIME FEATURES
# -----------------------------------
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["Weekday"] = df["Date"].dt.weekday
df["Quarter"] = df["Date"].dt.quarter

df["Is_Month_Start"] = (df["Day"] <= 3).astype(int)
df["Is_Weekend"] = df["Weekday"].isin([5,6]).astype(int)

# -----------------------------------
# USER BEHAVIOR FEATURES
# -----------------------------------
df["Prev_Amount"] = (
    df.groupby("User_ID")["Amount"]
      .shift(1)
)

df["Prev_Amount"] = df["Prev_Amount"].fillna(df["Amount"].median())

df["Rolling_3"] = (
    df.groupby("User_ID")["Amount"]
      .rolling(3)
      .mean()
      .reset_index(level=0, drop=True)
)

df["Rolling_3"] = df["Rolling_3"].fillna(df["Amount"].mean())

df["Rolling_7"] = (
    df.groupby("User_ID")["Amount"]
      .rolling(7)
      .mean()
      .reset_index(level=0, drop=True)
)

df["Rolling_7"] = df["Rolling_7"].fillna(df["Amount"].mean())

# -----------------------------------
# USER AGGREGATES
# -----------------------------------
df["User_Total_Spend"] = (
    df.groupby("User_ID")["Amount"]
      .transform("sum")
)

df["User_Avg_Spend"] = (
    df.groupby("User_ID")["Amount"]
      .transform("mean")
)

df["User_Transaction_Count"] = (
    df.groupby("User_ID")["Amount"]
      .transform("count")
)

# -----------------------------------
# CATEGORY FEATURES
# -----------------------------------
df["Category_Avg"] = (
    df.groupby("Category")["Amount"]
      .transform("mean")
)

df["Category_Total"] = (
    df.groupby("Category")["Amount"]
      .transform("sum")
)

# -----------------------------------
# TARGET LABELS
# -----------------------------------
high_threshold = df["Amount"].quantile(0.75)

df["High_Spend_Flag"] = (
    df["Amount"] > high_threshold
).astype(int)

df["Overspend_Label"] = (
    df["Amount"] > df["User_Avg_Spend"] * 1.5
).astype(int)

# Regression target remains Amount

# -----------------------------------
# SAVE
# -----------------------------------
df.to_csv(OUTPUT_FILE, index=False)

# -----------------------------------
# REPORT
# -----------------------------------
print("=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)
print("Saved:", OUTPUT_FILE)
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("=" * 60)