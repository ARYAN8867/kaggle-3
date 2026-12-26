import pandas as pd

columns = [
    "gender", "region", "senior_citizen", "partner",
    "dependents", "plan", "contract", "paperless_billing",
    "payment_method", "internet_service", "tech_support",
    "streaming_addon", "device_protection",
    "signup_channel", "churned", "cancellation_reason"
]

values = {col: set() for col in columns}

for chunk in pd.read_csv(
    "customers.csv",
    dtype=str,
    keep_default_na=False,
    chunksize=100000
):
    for col in columns:
        values[col].update(chunk[col].unique())

print("\n========== CUSTOMER CATEGORY VALUES ==========")

for col, items in values.items():
    print(f"\n{col}:")
    for item in sorted(items):
        print(" ", repr(item))

print("\n========== TEST DATA CATEGORY CHECK ==========")

test = pd.read_csv("test_customers.csv", dtype=str, keep_default_na=False)

for col in columns:
    if col in test.columns:
        print(f"\n{col}:")
        print(sorted(test[col].unique()))

print("\n========== COMPLETE ==========")
