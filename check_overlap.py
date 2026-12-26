import pandas as pd

train = pd.read_csv(
    "data/processed/customers_cleaned.csv",
    usecols=["customer_id", "age", "churned"],
    dtype=str
)

test = pd.read_csv(
    "test_customers.csv",
    usecols=["customer_id"],
    dtype=str
)

pred = pd.read_csv("model_predictions.csv", dtype=str)

train_ids = set(train["customer_id"])
test_ids = set(test["customer_id"])
pred_ids = set(pred["customer_id"])

print("========== CUSTOMER ID OVERLAP ==========")
print("Prediction rows:", len(pred))
print("Prediction IDs unique:", pred["customer_id"].nunique())
print("Overlap with training:", len(pred_ids & train_ids))
print("Overlap with test:", len(pred_ids & test_ids))

print("\n========== PREDICTION LABELS ==========")
print(pred["churned"].value_counts(dropna=False))

print("\n========== PREDICTION SCORE ==========")
pred["score"] = pd.to_numeric(pred["score"], errors="coerce")
print(pred["score"].describe())

print("\n========== AGE GROUP CHECK ==========")
print(pred["age_group"].value_counts(dropna=False))

print("\n========== TRAINING AGE CHECK ==========")
train["age"] = pd.to_numeric(train["age"], errors="coerce")
print(train["age"].describe())

print("\n========== SAMPLE CUSTOMER IDs ==========")
print(pred["customer_id"].head(10).tolist())
