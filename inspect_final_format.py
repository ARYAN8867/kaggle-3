import pandas as pd

sample = pd.read_csv("sample_submission (2).csv", dtype=str)
questions = pd.read_csv("questions (2).csv", dtype=str)

print("========== FEATURE RANKING ROWS ==========")
print(sample[sample["id"].str.startswith("FI_")].to_string(index=False))

print("\n========== QUESTION DEFINITIONS ==========")
print(questions.to_string(index=False))

print("\n========== PREDICTION FILE ==========")
pred = pd.read_csv("outputs/catboost_test_predictions.csv")
print(pred.head())
print("Prediction rows:", len(pred))
print("Unique IDs:", pred["customer_id"].nunique())
