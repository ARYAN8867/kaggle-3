p = "calculate_answers.py"

with open(p, "r", encoding="utf-8-sig") as f:
    content = f.read()

old = 'pred["actual"] = pred["churned"].map({"Yes": 1, "No": 0})'
new = 'pred["actual"] = pd.to_numeric(pred["churned"], errors="coerce")'

if old not in content:
    raise SystemExit("ERROR: Original line not found. No changes made.")

content = content.replace(old, new)

with open(p, "w", encoding="utf-8") as f:
    f.write(content)

print("SUCCESS: Numeric churn labels are now supported.")
