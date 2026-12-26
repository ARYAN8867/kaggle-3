import json
import pandas as pd
import numpy as np

print("========== LOADING FILES ==========")

sample = pd.read_csv("sample_submission (2).csv", dtype=str)
answers = json.load(open(
    "data/processed/answers_parts_a_c_d.json",
    encoding="utf-8"
))
importance = pd.read_csv(
    "outputs/analysis/catboost_feature_importance.csv"
)
predictions = pd.read_csv(
    "outputs/catboost_test_predictions.csv",
    dtype={"customer_id": str}
)

print("Sample rows:", len(sample))
print("Answer keys:", len(answers))
print("Feature importance rows:", len(importance))
print("Test predictions:", len(predictions))

print("\n========== VALIDATING INPUTS ==========")

assert len(sample) == 50073
assert sample["id"].is_unique
assert len(importance) == 20
assert importance["feature"].is_unique
assert len(predictions) == 50000
assert predictions["customer_id"].is_unique

assert set(importance["feature"]) == {
    "age", "gender", "region", "senior_citizen", "partner",
    "dependents", "plan", "contract", "paperless_billing",
    "payment_method", "monthly_charges", "internet_service",
    "tech_support", "streaming_addon", "device_protection",
    "late_payments", "data_usage_gb", "signup_channel",
    "num_tickets", "avg_ticket_sentiment"
}

print("Input checks passed.")

print("\n========== ASSIGNING FEATURE RANKS ==========")

importance = importance.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

importance["rank"] = range(1, 21)

feature_values = {
    "FI_" + row["feature"]: str(row["rank"])
    for _, row in importance.iterrows()
}

print(importance[["feature", "importance", "rank"]].to_string(index=False))

print("\n========== BUILDING ANSWER MAPPING ==========")

values = {}

for key, value in answers.items():
    values[key] = str(value)

values.update(feature_values)

print("Answer and ranking IDs:", len(values))

print("\n========== ADDING TEST PREDICTIONS ==========")

predictions["submission_id"] = "P_" + predictions["customer_id"]

if not predictions["churn_probability"].between(0, 1).all():
    raise ValueError("Invalid prediction probabilities")

prediction_values = dict(zip(
    predictions["submission_id"],
    predictions["churn_probability"].map(lambda x: format(x, ".12g"))
))

values.update(prediction_values)

print("Prediction IDs added:", len(prediction_values))

print("\n========== CHECKING ALL SUBMISSION IDS ==========")

expected_ids = set(sample["id"])
provided_ids = set(values)

missing = expected_ids - provided_ids
extra = provided_ids - expected_ids

print("Expected IDs:", len(expected_ids))
print("Provided IDs:", len(provided_ids))
print("Missing IDs:", len(missing))
print("Extra IDs:", len(extra))

if missing:
    print("Missing examples:", list(missing)[:10])

if extra:
    print("Extra examples:", list(extra)[:10])

if missing or extra:
    raise ValueError("Submission IDs do not match the official sample.")

print("\n========== CREATING SUBMISSION ==========")

submission = sample[["id"]].copy()
submission["value"] = submission["id"].map(values)

if submission["value"].isna().any():
    raise ValueError("Some submission values are missing.")

submission.to_csv("submission.csv", index=False)

print("\n========== FINAL VALIDATION ==========")

final = pd.read_csv("submission.csv", dtype=str)

assert len(final) == 50073
assert list(final.columns) == ["id", "value"]
assert final["id"].is_unique
assert final["value"].notna().all()
assert final["id"].tolist() == sample["id"].tolist()

print("Total rows:", len(final))
print("Unique IDs:", final["id"].nunique())
print("Missing values:", final["value"].isna().sum())
print("Duplicate IDs:", final["id"].duplicated().sum())

print("\nID category counts:")
print(final["id"].str.extract(r"^([A-Z]+)")[0].value_counts())

print("\nFirst 10 rows:")
print(final.head(10).to_string(index=False))

print("\nLast 10 rows:")
print(final.tail(10).to_string(index=False))

print("\nSUCCESS: submission.csv created and validated.")
