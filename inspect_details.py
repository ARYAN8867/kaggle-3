import pandas as pd
import json

# Full question list
q = pd.read_csv("questions (2).csv")
print("\n========== ALL 40 QUESTIONS ==========")
for _, row in q.iterrows():
    print(f"{row['id']} [{row['answer_format']}] {row['question']}")

# Check training data quality in chunks
print("\n========== CUSTOMER DATA QUALITY ==========")
total = 0
duplicates = 0
missing = {}
contract = {}
payment = {}

for chunk in pd.read_csv("customers.csv", dtype=str, keep_default_na=False, chunksize=100000):
    total += len(chunk)
    duplicates += int(chunk.duplicated().sum())

    for col in ["contract", "payment_method"]:
        counts = chunk[col].value_counts().to_dict()
        target = contract if col == "contract" else payment
        for k, v in counts.items():
            target[k] = target.get(k, 0) + v

    for col in chunk.columns:
        if col not in missing:
            missing[col] = 0
        missing[col] += int(chunk[col].str.strip().isin(["", "N/A", "?", "--"]).sum())

print("Raw rows:", total)
print("Exact duplicate rows detected within chunks:", duplicates)
print("Contract variants:", contract)
print("Payment method variants:", payment)
print("Missing tokens by column:", missing)

# Model prediction distribution
print("\n========== MODEL PREDICTIONS ==========")
model = pd.read_csv("model_predictions.csv")
print("Rows:", len(model))
print("Churn distribution:")
print(model["churned"].value_counts(dropna=False))
print("Score range:", model["score"].min(), model["score"].max())

# Submission requirements
print("\n========== SUBMISSION ==========")
sub = pd.read_csv("sample_submission (2).csv", dtype=str)
print("Rows:", len(sub))
print("ID counts by prefix:")
print(sub["id"].str.extract(r"^([A-Z_]+)")[0].value_counts().to_string())
print("Duplicate IDs:", sub["id"].duplicated().sum())

print("\n========== COMPLETE ==========")
