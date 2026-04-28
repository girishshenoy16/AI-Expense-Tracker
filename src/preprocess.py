import pandas as pd
import numpy as np
import os

# =====================================================
# PATHS
# =====================================================
INPUT_FILE = "data/raw/expenses.csv"

OUTPUT_DIR = "data/processed"
OUTPUT_FILE = f"{OUTPUT_DIR}/cleaned_expenses.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("RAW DATASET SHAPE:", df.shape)
print("=" * 60)

# =====================================================
# CHECK BEFORE CLEANING
# =====================================================
business_cols = [
    "User_ID", "Date", "City", "Category",
    "Merchant", "Amount", "Payment_Mode"
]

print("Duplicate Rows Before:",
      df.duplicated(subset=business_cols).sum())

print("Missing Values Before:")
print(df.isnull().sum())

# =====================================================
# REMOVE DUPLICATES
# =====================================================
df = df.drop_duplicates(subset=business_cols)

# =====================================================
# HANDLE MISSING VALUES
# =====================================================
df.dropna(inplace=True)

# =====================================================
# DATE CONVERSION
# =====================================================
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df.dropna(subset=["Date"], inplace=True)

# =====================================================
# TEXT CLEANING
# =====================================================
text_cols = ["City", "Category", "Merchant", "Payment_Mode"]

for col in text_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.title()
    )

# =====================================================
# VALIDATE AMOUNT
# =====================================================
df = df[df["Amount"] > 0]

# =====================================================
# OUTLIER TREATMENT (IQR)
# =====================================================
Q1 = df["Amount"].quantile(0.25)
Q3 = df["Amount"].quantile(0.75)
IQR = Q3 - Q1

upper = Q3 + 1.5 * IQR

df["Amount"] = np.where(
    df["Amount"] > upper,
    upper,
    df["Amount"]
)

# =====================================================
# DATE FEATURES
# =====================================================
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.month_name()

df["Day"] = df["Date"].dt.day
df["Weekday"] = df["Date"].dt.weekday
df["Weekday_Name"] = df["Date"].dt.day_name()

df["Quarter"] = df["Date"].dt.quarter

df["Is_Weekend"] = df["Weekday"].isin([5, 6]).astype(int)

# =====================================================
# SORT + RESET INDEX
# =====================================================
df = df.sort_values(
    by=["User_ID", "Date"]
).reset_index(drop=True)


# =====================================================
# SAVE FILE
# =====================================================
df.to_csv(OUTPUT_FILE, index=False)

# =====================================================
# FINAL REPORT
# =====================================================
print("=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)
print("Saved File:", OUTPUT_FILE)
print("Final Shape:", df.shape)

print("Duplicate Rows After:",
      df.duplicated(subset=business_cols).sum())

print("Missing Values After:",
      df.isnull().sum().sum())

print("=" * 60)