import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

# =====================================================
# SETTINGS
# =====================================================
np.random.seed(42)
random.seed(42)

N_ROWS = 10000

RAW_PATH = "data/raw"
FILE_PATH = f"{RAW_PATH}/expenses.csv"

os.makedirs(RAW_PATH, exist_ok=True)

# =====================================================
# MASTER DATA
# =====================================================
cities = ["Pune", "Mumbai", "Bengaluru", "Hyderabad", "Delhi"]

categories = [
    "Food", "Travel", "Shopping", "Bills", "Rent",
    "Entertainment", "Health", "Groceries", "Salary", "EMI"
]

payment_modes = [
    "UPI-PhonePe",
    "UPI-GooglePay",
    "UPI-Paytm",
    "Card",
    "Cash",
    "NetBanking"
]

merchant_map = {
    "Food": ["Swiggy", "Zomato", "Cafe", "Restaurant"],
    "Travel": ["Uber", "Ola", "Metro", "Fuel Station"],
    "Shopping": ["Amazon", "Flipkart", "Mall", "Local Store"],
    "Bills": ["Electricity", "Internet", "Water Bill"],
    "Rent": ["Landlord Transfer"],
    "Entertainment": ["Movie", "Netflix", "Gaming"],
    "Health": ["Pharmacy", "Clinic", "Gym"],
    "Groceries": ["DMart", "Reliance Fresh", "BigBasket"],
    "Salary": ["Employer Credit"],
    "EMI": ["Bank EMI"]
}

amount_ranges = {
    "Food": (120, 700),
    "Travel": (80, 900),
    "Shopping": (500, 6000),
    "Bills": (700, 5000),
    "Rent": (10000, 30000),
    "Entertainment": (150, 2500),
    "Health": (200, 7000),
    "Groceries": (300, 4000),
    "Salary": (25000, 120000),
    "EMI": (3000, 25000)
}

# =====================================================
# DATE RANGE
# =====================================================
start_date = datetime(2024, 1, 1)
end_date = datetime(2025, 12, 31)
days_range = (end_date - start_date).days

# =====================================================
# GENERATE DATA
# =====================================================
rows = []

for tx_id in range(1, N_ROWS + 1):

    user_id = random.randint(1001, 1300)

    date = start_date + timedelta(days=random.randint(0, days_range))

    day = date.day
    weekday = date.weekday()
    month = date.month

    city = random.choice(cities)

    # Realistic weighted spending behavior
    if day in [1, 2, 3]:
        category = random.choices(
            ["Rent", "Salary", "Bills", "Food"],
            weights=[35, 25, 20, 20]
        )[0]

    elif weekday in [5, 6]:
        category = random.choices(
            ["Shopping", "Entertainment", "Food", "Travel"],
            weights=[35, 25, 25, 15]
        )[0]

    elif month in [10, 11]:
        category = random.choices(
            ["Shopping", "Food", "Travel"],
            weights=[50, 30, 20]
        )[0]

    else:
        category = random.choice(categories)

    low, high = amount_ranges[category]
    amount = random.randint(low, high)

    merchant = random.choice(merchant_map[category])

    payment = random.choice(payment_modes)

    if category in ["Rent", "Salary"]:
        payment = "NetBanking"

    rows.append([
        tx_id,
        user_id,
        date.strftime("%Y-%m-%d"),
        city,
        category,
        merchant,
        amount,
        payment
    ])

# =====================================================
# DATAFRAME
# =====================================================
df = pd.DataFrame(rows, columns=[
    "Transaction_ID",
    "User_ID",
    "Date",
    "City",
    "Category",
    "Merchant",
    "Amount",
    "Payment_Mode"
])

# Remove accidental duplicates based on business columns
df = df.drop_duplicates(
    subset=[
        "User_ID", "Date", "City", "Category",
        "Merchant", "Amount", "Payment_Mode"
    ]
).reset_index(drop=True)

# Reassign Transaction IDs
df["Transaction_ID"] = range(1, len(df) + 1)

# Sort by date
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Save
df.to_csv(FILE_PATH, index=False)

# =====================================================
# REPORT
# =====================================================
print("=" * 60)
print("RAW DATA GENERATED SUCCESSFULLY")
print("=" * 60)
print("Saved File:", FILE_PATH)
print("Shape:", df.shape)
print("Duplicates:", df.duplicated().sum())
print("=" * 60)