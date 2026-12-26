import os
import json
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/analysis", exist_ok=True)

print("========== LOADING DATA ==========")

train = pd.read_csv("data/processed/customers_cleaned.csv", dtype=str)
test = pd.read_csv("test_customers.csv", dtype=str)
tickets = pd.read_csv("data/processed/ticket_customer_features.csv")

target = "churned"

features = [
    "age", "gender", "region", "senior_citizen", "partner",
    "dependents", "plan", "contract", "paperless_billing",
    "payment_method", "monthly_charges", "internet_service",
    "tech_support", "streaming_addon", "device_protection",
    "late_payments", "data_usage_gb", "signup_channel",
    "num_tickets", "avg_ticket_sentiment"
]

numeric_features = [
    "age", "monthly_charges", "late_payments",
    "data_usage_gb", "num_tickets", "avg_ticket_sentiment"
]

print("Training rows:", len(train))
print("Test rows:", len(test))

print("\n========== PREPARING FEATURES ==========")

def normalize_contract(x):
    if pd.isna(x):
        return "__MISSING__"
    x = str(x).strip().lower().replace(" ", "").replace("-", "")
    mapping = {
        "m2m": "month-to-month",
        "monthtomonth": "month-to-month",
        "1yr": "one year",
        "1year": "one year",
        "oneyear": "one year",
        "2yr": "two year",
        "2year": "two year",
        "twoyear": "two year"
    }
    return mapping.get(x, x)

def normalize_payment(x):
    if pd.isna(x):
        return "__MISSING__"
    x = str(x).strip().lower()
    x = " ".join(x.split())
    mapping = {
        "bank transfer (auto)": "bank transfer",
        "bank transfer": "bank transfer",
        "cc": "credit card",
        "credit card (auto)": "credit card",
        "e-check": "electronic check",
        "echeck": "electronic check",
        "electronic check": "electronic check",
        "mail check": "mailed check"
    }
    return mapping.get(x, x)

for df in (train, test):
    df["contract"] = df["contract"].map(normalize_contract)
    df["payment_method"] = df["payment_method"].map(normalize_payment)

ticket_cols = ["customer_id", "num_tickets", "avg_ticket_sentiment"]

train = train.merge(tickets[ticket_cols], on="customer_id", how="left")
test = test.merge(tickets[ticket_cols], on="customer_id", how="left")

for df in (train, test):
    df["num_tickets"] = df["num_tickets"].fillna(0)
    df["avg_ticket_sentiment"] = df["avg_ticket_sentiment"].fillna(0)

X = train[features].copy()
X_test = test[features].copy()

y = train[target].map({"Yes": 1, "No": 0})

if y.isna().any():
    y = pd.to_numeric(train[target], errors="coerce")

if y.isna().any():
    raise ValueError("Target contains unknown values")

for col in numeric_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

cat_features = [c for c in features if c not in numeric_features]

for col in cat_features:
    X[col] = X[col].fillna("__MISSING__").astype(str)
    X_test[col] = X_test[col].fillna("__MISSING__").astype(str)

print("Categorical features:", cat_features)

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAINING CATBOOST ==========")

model = CatBoostClassifier(
    iterations=2500,
    learning_rate=0.04,
    depth=8,
    loss_function="Logloss",
    eval_metric="AUC",
    l2_leaf_reg=5,
    random_seed=42,
    verbose=100,
    early_stopping_rounds=150,
    thread_count=-1,
    allow_writing_files=False
)

model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)

valid_prob = model.predict_proba(X_valid)[:, 1]
auc = roc_auc_score(y_valid, valid_prob)

print("\n========== VALIDATION RESULT ==========")
print("Best iteration:", model.get_best_iteration())
print("CatBoost ROC AUC:", auc)
print("Previous LightGBM ROC AUC: 0.723718")

print("\n========== FEATURE IMPORTANCE ==========")

importance = pd.DataFrame({
    "feature": features,
    "importance": model.get_feature_importance()
}).sort_values("importance", ascending=False)

print(importance.to_string(index=False))

importance.to_csv(
    "outputs/analysis/catboost_feature_importance.csv",
    index=False
)

print("\n========== GENERATING TEST PREDICTIONS ==========")

test_prob = model.predict_proba(X_test)[:, 1]

predictions = pd.DataFrame({
    "customer_id": test["customer_id"],
    "churn_probability": test_prob
})

predictions.to_csv(
    "outputs/catboost_test_predictions.csv",
    index=False
)

model.save_model("outputs/models/catboost_model.cbm")

with open("outputs/models/catboost_metadata.json", "w") as f:
    json.dump({
        "model": "CatBoost",
        "validation_auc": float(auc),
        "best_iteration": int(model.get_best_iteration()),
        "features": features
    }, f, indent=4)

print("Predictions:", len(predictions))
print("Saved CatBoost model and predictions.")
print("\nCATBOOST TRAINING COMPLETE.")

