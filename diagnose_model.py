import pandas as pd

df = pd.read_csv("data/processed/customers_cleaned.csv", dtype=str)

print("TARGET DISTRIBUTION")
print(df["churned"].value_counts(dropna=False))

print("\nTARGET UNIQUE VALUES")
print(df["churned"].unique())

print("\nDATASET SHAPE")
print(df.shape)

print("\nMISSING VALUES IN FEATURES")
features = [
    "age", "gender", "region", "senior_citizen", "partner",
    "dependents", "plan", "contract", "paperless_billing",
    "payment_method", "monthly_charges", "internet_service",
    "tech_support", "streaming_addon", "device_protection",
    "late_payments", "data_usage_gb", "signup_channel"
]

for col in features:
    missing = df[col].isin(["", "N/A", "?", "--"]).sum()
    print(f"{col}: {missing}")

print("\nMODEL PREDICTIONS FILE")
pred = pd.read_csv("model_predictions.csv", dtype=str)
print("Shape:", pred.shape)
print("Columns:", pred.columns.tolist())
print(pred.head())
