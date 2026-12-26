p = "train_model.py"

with open(p, "r", encoding="utf-8-sig") as f:
    s = f.read()

replacements = {
    "n_estimators=2000,": "n_estimators=3000,",
    "learning_rate=0.04,": "learning_rate=0.03,",
    "num_leaves=31,": "num_leaves=63,",
    "min_child_samples=100,": "min_child_samples=50,",
    "colsample_bytree=0.85,": "colsample_bytree=0.90,",
    "max_bin=127,": "max_bin=255,"
}

for old, new in replacements.items():
    if old not in s:
        raise SystemExit("Missing expected parameter: " + old)
    s = s.replace(old, new)

with open("train_model_tuned.py", "w", encoding="utf-8") as f:
    f.write(s)

print("Tuned training script created successfully.")
