import pandas as pd

test = pd.read_csv("test_customers.csv", dtype=str, keep_default_na=False)
sample = pd.read_csv("sample_submission (2).csv", dtype=str, keep_default_na=False)
tickets = pd.read_csv("data/processed/ticket_customer_features.csv")

print("\n========== TEST DATA ==========")
print("Rows:", len(test))
print("Columns:", list(test.columns))
print("Duplicate customer IDs:", test["customer_id"].duplicated().sum())

print("\n========== TICKET FEATURES ==========")
print("Rows:", len(tickets))
print("Duplicate customer IDs:", tickets["customer_id"].duplicated().sum())
print("Customers matched to test:", test["customer_id"].isin(tickets["customer_id"]).sum())

print("\n========== SAMPLE SUBMISSION ==========")
print("Rows:", len(sample))
print("Columns:", list(sample.columns))
print("Duplicate IDs:", sample["id"].duplicated().sum())
print("\nID counts:")
print(sample["id"].str.extract(r"^([A-Z]+)") [0].value_counts().to_string())
print("\nFirst 10 rows:")
print(sample.head(10).to_string(index=False))
print("\nLast 5 rows:")
print(sample.tail(5).to_string(index=False))
