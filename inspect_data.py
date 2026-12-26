import pandas as pd
import json
from pathlib import Path

print("\n========== CSV FILE INSPECTION ==========")

csv_files = [
    "customers.csv",
    "test_customers.csv",
    "model_predictions.csv",
    "questions (2).csv",
    "sample_submission (2).csv"
]

for filename in csv_files:
    print(f"\n--- {filename} ---")
    df = pd.read_csv(filename, dtype=str, nrows=5)
    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string(index=False))

print("\n========== EXCEL INSPECTION ==========")

xls = pd.ExcelFile("billing.xlsx")
print("Sheets:", xls.sheet_names)

for sheet in xls.sheet_names:
    df = pd.read_excel("billing.xlsx", sheet_name=sheet, nrows=5)
    print(f"\n--- Sheet: {sheet} ---")
    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string(index=False))

print("\n========== JSON INSPECTION ==========")

with open("tickets.json", "r", encoding="utf-8") as f:
    beginning = f.read(2000)

print("First 2000 characters:")
print(beginning)

print("\n========== STARTER NOTEBOOK ==========")

import nbformat

notebook = nbformat.read("starter_notebook (1).ipynb", as_version=4)

for i, cell in enumerate(notebook.cells):
    if cell.cell_type == "markdown":
        print(f"\nMarkdown cell {i}:")
        print(cell.source[:1000])
    elif cell.cell_type == "code":
        print(f"\nCode cell {i}:")
        print(cell.source[:1500])

print("\n========== INSPECTION COMPLETE ==========")
