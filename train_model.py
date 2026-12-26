import os
import json
import re
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/analysis", exist_ok=True)

print("========== LOADING DATA ==========")

train = pd.read_csv(
    "data/processed/customers_cleaned.csv",
    dtype=str,
    keep_default_na=False
)

test = pd.read_csv(
    "test_customers.csv",
    dtype=str,
    keep_default_na=False
)

tickets = pd.read_csv(
    "data/processed/ticket_customer_features.csv"
)

print("Training customers:", len(train))
print("Test customers:", len(test))
print("Ticket records:", len(tickets))

# --------------------------------------------------
# FEATURE DEFINITIONS
# --------------------------------------------------

features = [
    "age",
    "gender",
    "region",
    "senior_citizen",
    "partner",
    "dependents",
    "plan",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "internet_service",
    "tech_support",
    "streaming_addon",
    "device_protection",
    "late_payments",
    "data_usage_gb",
    "signup_channel",
    "num_tickets",
    "avg_ticket_sentiment"
]

categorical = [
    "gender",
    "region",
    "senior_citizen",
    "partner",
    "dependents",
    "plan",
    "contract",
    "paperless_billing",
    "payment_method",
    "internet_service",
    "tech_support",
    "streaming_addon",
    "device_protection",
    "signup_channel"
]

numeric = [
    "age",
    "monthly_charges",
    "late_payments",
    "data_usage_gb",
    "num_tickets",
    "avg_ticket_sentiment"
]

# --------------------------------------------------
# CATEGORY CANONICALIZATION
# --------------------------------------------------

def canonical_contract(value):
    key = re.sub(r"[^a-z0-9]", "", str(value).lower())

    mapping = {
        "m2m": "Month-to-month",
        "monthtomonth": "Month-to-month",
        "1year": "One year",
        "oneyear": "One year",
        "1yr": "One year",
        "2year": "Two year",
        "twoyear": "Two year",
        "2yr": "Two year"
    }

    return mapping.get(key, value)

def canonical_payment(value):
    key = re.sub(r"[^a-z0-9]", "", str(value).lower())

    mapping = {
        "electroniccheck": "Electronic check",
        "echeck": "Electronic check",
        "creditcard": "Credit card",
        "cc": "Credit card",
        "banktransfer": "Bank transfer",
        "banktransferauto": "Bank transfer",
        "mailedcheck": "Mailed check",
        "mailcheck": "Mailed check"
    }

    return mapping.get(key, value)

for frame in [train, test]:
    frame["contract"] = frame["contract"].apply(
        canonical_contract
    )

    frame["payment_method"] = frame["payment_method"].apply(
        canonical_payment
    )

# --------------------------------------------------
# TARGET
# --------------------------------------------------

y = train["churned"].map({"Yes": 1, "No": 0})

if y.isna().any():
    raise ValueError("Unexpected churn labels in training data.")

y = y.astype("int8")

print("\nChurn distribution:")
print(y.value_counts().to_string())

# --------------------------------------------------
# TICKET FEATURES
# --------------------------------------------------

print("\n========== MERGING TICKET FEATURES ==========")

ticket_columns = [
    "customer_id",
    "num_tickets",
    "avg_ticket_sentiment"
]

train = train.merge(
    tickets[ticket_columns],
    on="customer_id",
    how="left",
    validate="one_to_one"
)

test = test.merge(
    tickets[ticket_columns],
    on="customer_id",
    how="left",
    validate="one_to_one"
)

for frame in [train, test]:
    frame["num_tickets"] = frame["num_tickets"].fillna(0)
    frame["avg_ticket_sentiment"] = (
        frame["avg_ticket_sentiment"].fillna(0)
    )

print("Training ticket matches:",
      train["num_tickets"].gt(0).sum())

print("Test ticket matches:",
      test["num_tickets"].gt(0).sum())

# --------------------------------------------------
# PREPARE FEATURES
# --------------------------------------------------

X = train[features].copy()
X_test = test[features].copy()

missing_tokens = ["", "N/A", "?", "--"]

for col in numeric:
    X[col] = pd.to_numeric(
        X[col].replace(missing_tokens, np.nan),
        errors="coerce"
    )

    X_test[col] = pd.to_numeric(
        X_test[col].replace(missing_tokens, np.nan),
        errors="coerce"
    )

for col in categorical:
    X[col] = X[col].replace(missing_tokens, "__MISSING__")
    X_test[col] = X_test[col].replace(
        missing_tokens, "__MISSING__"
    )

    categories = sorted(
        set(X[col].astype(str).unique()) |
        set(X_test[col].astype(str).unique())
    )

    X[col] = pd.Categorical(
        X[col].astype(str),
        categories=categories
    )

    X_test[col] = pd.Categorical(
        X_test[col].astype(str),
        categories=categories
    )

# --------------------------------------------------
# VALIDATION SPLIT
# --------------------------------------------------

print("\n========== TRAINING LIGHTGBM ==========")

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training split:", len(X_train))
print("Validation split:", len(X_valid))

model = lgb.LGBMClassifier(
    objective="binary",
    boosting_type="gbdt",
    n_estimators=2000,
    learning_rate=0.04,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_alpha=0.1,
    reg_lambda=1.0,
    max_bin=127,
    n_jobs=-1,
    random_state=42,
    verbosity=-1
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="auc",
    categorical_feature=categorical,
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(100)
    ]
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

valid_predictions = model.predict_proba(
    X_valid,
    num_iteration=model.best_iteration_
)[:, 1]

validation_auc = roc_auc_score(
    y_valid,
    valid_predictions
)

print("\n========== VALIDATION RESULT ==========")
print("Best iteration:", model.best_iteration_)
print("Validation ROC AUC:", validation_auc)

# --------------------------------------------------
# FEATURE IMPORTANCE RANKING
# --------------------------------------------------

print("\n========== FEATURE IMPORTANCE ==========")

importance = pd.DataFrame({
    "feature": features,
    "gain": model.booster_.feature_importance(
        importance_type="gain"
    ),
    "split": model.booster_.feature_importance(
        importance_type="split"
    )
})

importance = importance.sort_values(
    "gain",
    ascending=False
).reset_index(drop=True)

importance["rank"] = np.arange(1, len(importance) + 1)

importance.to_csv(
    "outputs/analysis/feature_importance.csv",
    index=False
)

for _, row in importance.iterrows():
    print(
        f"{int(row['rank']):2d}. "
        f"{row['feature']:24s} "
        f"Gain: {row['gain']:.2f}"
    )

# --------------------------------------------------
# FINAL TEST PREDICTIONS
# --------------------------------------------------

print("\n========== GENERATING TEST PREDICTIONS ==========")

test_predictions = model.predict_proba(
    X_test,
    num_iteration=model.best_iteration_
)[:, 1]

prediction_df = pd.DataFrame({
    "customer_id": test["customer_id"],
    "probability": test_predictions
})

prediction_df.to_csv(
    "outputs/test_predictions.csv",
    index=False
)

# Save trained model
joblib.dump(
    model,
    "outputs/models/lightgbm_model.pkl"
)

# Save metadata
metadata = {
    "validation_auc": float(validation_auc),
    "best_iteration": int(model.best_iteration_),
    "training_rows": int(len(train)),
    "test_rows": int(len(test)),
    "features": features
}

with open(
    "outputs/models/model_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\nPrediction count:", len(prediction_df))
print("Minimum probability:", prediction_df["probability"].min())
print("Maximum probability:", prediction_df["probability"].max())

print("\nSaved:")
print("outputs/test_predictions.csv")
print("outputs/analysis/feature_importance.csv")
print("outputs/models/lightgbm_model.pkl")
print("outputs/models/model_metadata.json")

print("\n========== MODEL TRAINING COMPLETE ==========")
