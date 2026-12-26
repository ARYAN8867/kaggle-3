import pandas as pd

seen = set()
duplicate_count = 0
total_rows = 0

variants = {
    "contract": set(),
    "payment_method": set()
}

for chunk in pd.read_csv(
    "customers.csv",
    dtype=str,
    keep_default_na=False,
    chunksize=50000
):
    total_rows += len(chunk)

    for col in variants:
        variants[col].update(chunk[col].unique())

    hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    ).to_numpy()

    for h in hashes:
        value = int(h)
        if value in seen:
            duplicate_count += 1
        else:
            seen.add(value)

print("\n========== GLOBAL DUPLICATE CHECK ==========")
print("Raw rows:", total_rows)
print("Exact duplicate rows:", duplicate_count)
print("Rows after deduplication:", total_rows - duplicate_count)

print("\n========== CONTRACT SPELLINGS ==========")
for value in sorted(variants["contract"]):
    print(repr(value))

print("\n========== PAYMENT METHOD SPELLINGS ==========")
for value in sorted(variants["payment_method"]):
    print(repr(value))

print("\n========== COMPLETE ==========")
