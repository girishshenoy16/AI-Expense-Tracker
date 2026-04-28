import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------------
# Setup
# -----------------------------------
sns.set_style("whitegrid")

INPUT_FILE = "data/processed/cleaned_expenses.csv"
OUTPUT_DIR = "outputs/eda_charts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------
# Load Data
# -----------------------------------
df = pd.read_csv(INPUT_FILE)

df["Date"] = pd.to_datetime(df["Date"])

# -----------------------------------
# 1. Category Spend
# -----------------------------------
plt.figure(figsize=(10,6))

df.groupby("Category")["Amount"] \
  .sum() \
  .sort_values() \
  .plot(kind="barh")

plt.title("Total Spending by Category")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/category_spend.png")
plt.close()

# -----------------------------------
# 2. Monthly Trend
# -----------------------------------
plt.figure(figsize=(10,6))

df.groupby("Month")["Amount"] \
  .sum() \
  .plot(marker="o")

plt.title("Monthly Spending Trend")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/monthly_trend.png")
plt.close()

# -----------------------------------
# 3. City Spend
# -----------------------------------
plt.figure(figsize=(10,6))

df.groupby("City")["Amount"] \
  .sum() \
  .sort_values() \
  .plot(kind="bar")

plt.title("City Wise Spending")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/city_spend.png")
plt.close()

# -----------------------------------
# 4. Payment Mode Pie
# -----------------------------------
plt.figure(figsize=(8,8))

df.groupby("Payment_Mode")["Amount"] \
  .sum() \
  .plot(kind="pie", autopct="%1.1f%%")

plt.ylabel("")
plt.title("Payment Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/payment_mode.png")
plt.close()

# -----------------------------------
# 5. Weekend vs Weekday
# -----------------------------------
plt.figure(figsize=(8,6))

df.groupby("Is_Weekend")["Amount"] \
  .mean() \
  .plot(kind="bar")

plt.xticks([0,1], ["Weekday","Weekend"], rotation=0)
plt.title("Average Spend: Weekday vs Weekend")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/weekend_vs_weekday.png")
plt.close()

# -----------------------------------
# 6. Outlier Detection
# -----------------------------------
plt.figure(figsize=(10,6))
sns.boxplot(x=df["Amount"])
plt.title("Amount Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/boxplot_amount.png")
plt.close()

print("EDA Completed Successfully")