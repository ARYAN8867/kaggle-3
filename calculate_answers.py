import json
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

print("Loading cleaned customer data...")

df = pd.read_csv(
    "data/processed/customers_cleaned.csv",
    dtype=str,
    keep_default_na=False
)

answers = {}

MISSING = {"", "N/A", "?", "--"}

def numeric(series):
    return pd.to_numeric(
        series.replace(list(MISSING), np.nan),
        errors="coerce"
    )

def date_parse(series):
    return pd.to_datetime(
        series.replace("", np.nan),
        format="mixed",
        errors="coerce"
    )

def churn_rate(frame):
    values = frame["churned"].map({"Yes": 1, "No": 0})
    return values.mean() * 100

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

# --------------------------------------------------
# CLEAN AND PREPARE COLUMNS
# --------------------------------------------------

df["churn_binary"] = df["churned"].map({"Yes": 1, "No": 0})

for col in [
    "age", "monthly_charges", "total_charges",
    "tenure_months", "data_usage_gb", "late_payments"
]:
    if col in df.columns:
        df[col + "_num"] = numeric(df[col])

df["signup_date_parsed"] = date_parse(df["signup_date"])
df["churn_date_parsed"] = date_parse(df["churn_date"])

df["contract_canonical"] = df["contract"].apply(canonical_contract)
df["payment_canonical"] = df["payment_method"].apply(canonical_payment)

# --------------------------------------------------
# PART A: Q01-Q30
# --------------------------------------------------

print("\n========== PART A: Q01-Q30 ==========")

answers["Q01"] = int(len(df))

answers["Q02"] = float(df["churn_binary"].mean() * 100)

month_frame = df[
    df["contract_canonical"] == "Month-to-month"
]
answers["Q03"] = float(churn_rate(month_frame))

region_rates = df.groupby("region")["churn_binary"].mean()
answers["Q04"] = str(region_rates.idxmax())

plan_means = df.assign(
    monthly_numeric=numeric(df["monthly_charges"])
).groupby("plan")["monthly_numeric"].mean()

answers["Q05"] = str(plan_means.idxmax())

answers["Q06"] = float(df["tenure_months_num"].mean())
answers["Q07"] = float(df["monthly_charges_num"].median())
answers["Q08"] = float(df["monthly_charges_num"].std(ddof=1))
answers["Q09"] = float(df["monthly_charges_num"].skew())

charges = df["monthly_charges_num"].dropna()
q1 = charges.quantile(0.25)
q3 = charges.quantile(0.75)
iqr = q3 - q1

answers["Q10"] = int(
    ((charges < q1 - 1.5 * iqr) |
     (charges > q3 + 1.5 * iqr)).sum()
)

pair = df[["tenure_months_num", "churn_binary"]].dropna()
answers["Q11"] = float(
    pair["tenure_months_num"].corr(pair["churn_binary"])
)
answers["Q12"] = float(
    pair["tenure_months_num"].corr(
        pair["churn_binary"], method="spearman"
    )
)

pair = df[["monthly_charges_num", "total_charges_num"]].dropna()
answers["Q13"] = float(
    pair["monthly_charges_num"].corr(pair["total_charges_num"])
)

pair = df[["tenure_months_num", "monthly_charges_num"]].dropna()
answers["Q14"] = float(
    pair["tenure_months_num"].cov(pair["monthly_charges_num"])
)

pair = df[["tenure_months_num", "total_charges_num"]].dropna()
x = pair["tenure_months_num"]
y = pair["total_charges_num"]

slope = y.cov(x) / x.var(ddof=1)
intercept = y.mean() - slope * x.mean()

answers["Q15"] = float(slope)
answers["Q16"] = float(intercept)

answers["Q17"] = str(
    df["payment_canonical"].value_counts().idxmax()
)

answers["Q18"] = float(
    (df["paperless_billing"] == "Yes").mean()
)

fiber = df[df["internet_service"] == "Fiber optic"]
answers["Q19"] = float(churn_rate(fiber))

# Ticket statistics
print("Loading ticket features...")

tickets = pd.read_csv(
    "data/processed/ticket_customer_features.csv"
)

ticket_summary = json.load(
    open("data/processed/ticket_summary.json", encoding="utf-8")
)

answers["Q20"] = float(
    ticket_summary["mean_tickets_per_customer"]
)

answers["Q21"] = str(
    ticket_summary["most_common_ticket_category"]
)

answers["Q22"] = float(
    ticket_summary["mean_resolution_hours"]
)

# Ticket-weighted sentiment among training customers
ticket_join = df[
    ["customer_id", "churn_binary"]
].merge(
    tickets,
    on="customer_id",
    how="inner"
)

ticket_join["sentiment_sum"] = (
    ticket_join["avg_ticket_sentiment"] *
    ticket_join["num_tickets"]
)

for label, question in [(1, "Q23"), (0, "Q24")]:
    subset = ticket_join[
        ticket_join["churn_binary"] == label
    ]

    answers[question] = float(
        subset["sentiment_sum"].sum() /
        subset["num_tickets"].sum()
    )

# Q25
answers["Q25"] = int(
    (df["signup_date_parsed"].dt.year == 2023).sum()
)

# Q26: MonthlyBilling workbook
billing = pd.read_excel(
    "billing.xlsx",
    sheet_name="MonthlyBilling"
)

billing["month"] = billing["month"].astype(str).str.strip()
billing["plan"] = billing["plan"].astype(str).str.strip()

billing_match = billing[
    (billing["month"] == "2024-06") &
    (billing["plan"].str.lower() == "premium")
]

if len(billing_match) != 1:
    raise ValueError(
        "Expected exactly one Premium row for 2024-06 "
        "in MonthlyBilling. Found: " + str(len(billing_match))
    )

answers["Q26"] = int(billing_match.iloc[0]["active_customers"])

# Q27
churned = df[df["churned"] == "Yes"]
reasons = churned[
    churned["cancellation_reason"].isin(MISSING) == False
]["cancellation_reason"]

answers["Q27"] = str(reasons.value_counts().idxmax())

# Q28
answers["Q28"] = float(
    churned["tenure_months_num"].mean()
)

# Q29
senior = df[df["senior_citizen"] == "Yes"]
answers["Q29"] = float(churn_rate(senior))

# Q30
plan_rates = df.groupby("plan")["churn_binary"].mean()
answers["Q30"] = str(plan_rates.idxmax())

# --------------------------------------------------
# PART C: Q31-Q40 AND THR
# --------------------------------------------------

print("\n========== PART C: Q31-Q40 ==========")

pred = pd.read_csv(
    "model_predictions.csv",
    dtype={"customer_id": str}
)

pred["score"] = pd.to_numeric(pred["score"], errors="coerce")
pred["actual"] = pd.to_numeric(pred["churned"], errors="coerce")

pred = pred.dropna(subset=["score", "actual"])
pred["actual"] = pred["actual"].astype(int)

actual = pred["actual"].to_numpy()
scores = pred["score"].to_numpy()

predicted = scores >= 0.5

tn = int(((actual == 0) & (~predicted)).sum())
fp = int(((actual == 0) & predicted).sum())
fn = int(((actual == 1) & (~predicted)).sum())
tp = int(((actual == 1) & predicted).sum())

answers["Q31"] = tn
answers["Q32"] = fp
answers["Q33"] = fn
answers["Q34"] = tp

recall = tp / (tp + fn) if tp + fn else 0
precision = tp / (tp + fp) if tp + fp else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

answers["Q35"] = float(recall)
answers["Q36"] = float(precision)
answers["Q37"] = float(f1)
answers["Q38"] = float(roc_auc_score(actual, scores))

pred["predicted"] = predicted.astype(int)

age_results = pred.groupby("age_group").apply(
    lambda g: pd.Series({
        "fn": int(((g["actual"] == 1) &
                   (g["predicted"] == 0)).sum()),
        "positive": int((g["actual"] == 1).sum())
    }),
    include_groups=False
)

age_results["fnr"] = (
    age_results["fn"] / age_results["positive"].replace(0, np.nan)
)

valid_age = age_results.dropna(subset=["fnr"])

answers["Q39"] = str(valid_age["fnr"].idxmax())
answers["Q40"] = float(
    valid_age["fnr"].max() - valid_age["fnr"].min()
)

# Find cost-minimizing threshold
threshold_results = []

for threshold in np.arange(0.01, 1.00, 0.01):
    guess = scores >= threshold

    false_negative = int(
        ((actual == 1) & (~guess)).sum()
    )
    false_positive = int(
        ((actual == 0) & guess).sum()
    )

    cost = false_negative * 500 + false_positive * 50

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "false_negative": false_negative,
        "false_positive": false_positive,
        "cost": cost
    })

best_threshold = min(
    threshold_results,
    key=lambda row: row["cost"]
)

answers["THR"] = best_threshold["threshold"]

# --------------------------------------------------
# PART D: RETENTION CURVE
# --------------------------------------------------

print("\n========== PART D: RETENTION ==========")

cohort = df[
    df["signup_date_parsed"].dt.year == 2023
].copy()

if len(cohort) == 0:
    raise ValueError("No 2023 signup cohort found.")

for month in range(1, 13):
    deadline = (
        cohort["signup_date_parsed"] +
        pd.to_timedelta(month * 30, unit="D")
    )

    retained = (
        cohort["churn_date_parsed"].isna() |
        (cohort["churn_date_parsed"] >= deadline)
    )

    answers[f"RET_{month:02d}"] = float(retained.mean())

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

with open(
    "data/processed/answers_parts_a_c_d.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(answers, f, indent=4, allow_nan=False)

with open(
    "data/processed/threshold_analysis.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "best_threshold": best_threshold,
        "all_thresholds": threshold_results
    }, f, indent=4)

print("\n========== CALCULATED ANSWERS ==========")

for key in sorted(answers):
    print(f"{key}: {answers[key]}")

print("\nBest threshold details:")
print(best_threshold)

print("\n2023 retention cohort:", len(cohort))

print("\nSaved:")
print("data/processed/answers_parts_a_c_d.json")
print("data/processed/threshold_analysis.json")

print("\n========== CALCULATION COMPLETE ==========")
