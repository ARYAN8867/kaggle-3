import os
import json
import ijson
import pandas as pd
import numpy as np
from collections import Counter

os.makedirs("data/processed", exist_ok=True)

# --------------------------------------------------
# PART 1: REMOVE GLOBAL DUPLICATES
# --------------------------------------------------

input_file = "customers.csv"
output_file = "data/processed/customers_cleaned.csv"

print("\n========== CUSTOMER DATA CLEANING ==========")

seen_hashes = set()
total_rows = 0
unique_rows = 0
duplicate_rows = 0
first_chunk = True

for chunk in pd.read_csv(
    input_file,
    dtype=str,
    keep_default_na=False,
    chunksize=100000
):
    total_rows += len(chunk)

    row_hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    ).to_numpy()

    keep_mask = []

    for h in row_hashes:
        value = int(h)

        if value in seen_hashes:
            keep_mask.append(False)
            duplicate_rows += 1
        else:
            keep_mask.append(True)
            seen_hashes.add(value)
            unique_rows += 1

    clean_chunk = chunk.loc[keep_mask]

    clean_chunk.to_csv(
        output_file,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

    print(
        f"Processed: {total_rows:,} | "
        f"Unique: {unique_rows:,} | "
        f"Duplicates: {duplicate_rows:,}"
    )

print("\nCustomer cleaning completed.")
print("Raw rows:", f"{total_rows:,}")
print("Unique rows:", f"{unique_rows:,}")
print("Duplicate rows:", f"{duplicate_rows:,}")
print("Saved:", output_file)

# --------------------------------------------------
# PART 2: STREAM TICKET JSON
# --------------------------------------------------

print("\n========== TICKET DATA PROCESSING ==========")

ticket_file = "tickets.json"
ticket_output = "data/processed/ticket_customer_features.csv"
summary_output = "data/processed/ticket_summary.json"

customer_features = {}

category_counts = Counter()

total_tickets = 0
total_resolution = 0.0
resolution_count = 0
total_sentiment = 0.0
sentiment_count = 0
ticket_customers = 0

with open(ticket_file, "rb") as f:

    for customer_record in ijson.items(f, "item"):

        customer_id = str(customer_record.get("customer_id", ""))

        if not customer_id:
            continue

        ticket_customers += 1

        count = 0
        sentiment_sum = 0.0
        sentiment_n = 0

        for ticket in customer_record.get("tickets", []):

            total_tickets += 1
            count += 1

            category = ticket.get("category")

            if category not in (None, ""):
                category_counts[str(category)] += 1

            sentiment = ticket.get("sentiment")

            try:
                if sentiment not in (None, ""):
                    sentiment = float(sentiment)

                    if np.isfinite(sentiment):
                        sentiment_sum += sentiment
                        sentiment_n += 1
                        total_sentiment += sentiment
                        sentiment_count += 1
            except (ValueError, TypeError):
                pass

            resolution = ticket.get("resolution_hours")

            try:
                if resolution not in (None, ""):
                    resolution = float(resolution)

                    if np.isfinite(resolution):
                        total_resolution += resolution
                        resolution_count += 1
            except (ValueError, TypeError):
                pass

        customer_features[customer_id] = {
            "customer_id": customer_id,
            "num_tickets": count,
            "avg_ticket_sentiment": (
                sentiment_sum / sentiment_n
                if sentiment_n > 0 else 0.0
            )
        }

        if ticket_customers % 100000 == 0:
            print(
                f"Customers processed: {ticket_customers:,} | "
                f"Tickets: {total_tickets:,}"
            )

# Save customer-level ticket features
ticket_df = pd.DataFrame(
    customer_features.values()
)

ticket_df.to_csv(ticket_output, index=False)

# --------------------------------------------------
# PART 3: SAVE OVERALL TICKET STATISTICS
# --------------------------------------------------

summary = {
    "ticket_customers": ticket_customers,
    "total_tickets": total_tickets,
    "mean_tickets_per_customer": (
        total_tickets / ticket_customers
        if ticket_customers else 0
    ),
    "most_common_ticket_category": (
        category_counts.most_common(1)[0][0]
        if category_counts else None
    ),
    "ticket_category_counts": dict(category_counts),
    "mean_resolution_hours": (
        total_resolution / resolution_count
        if resolution_count else None
    ),
    "mean_ticket_sentiment": (
        total_sentiment / sentiment_count
        if sentiment_count else None
    ),
    "sentiment_observations": sentiment_count,
    "resolution_observations": resolution_count
}

with open(summary_output, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nTicket processing completed.")
print("Customers in tickets:", f"{ticket_customers:,}")
print("Total tickets:", f"{total_tickets:,}")
print("Mean tickets per customer:", summary["mean_tickets_per_customer"])
print("Most common category:", summary["most_common_ticket_category"])
print("Mean resolution hours:", summary["mean_resolution_hours"])
print("Mean ticket sentiment:", summary["mean_ticket_sentiment"])

print("\nSaved files:")
print(ticket_output)
print(summary_output)

print("\n========== PREPARATION COMPLETE ==========")
