"""
Create a deliberately "drifted" copy of the serving data, to show how the
pipeline, its cache and its lineage react when upstream data changes.

Three realistic upstream problems are introduced:
- trip_start_day is missing, as if an upstream export dropped the column
- a third of the rows use a payment type the schema has never seen ("Mobile Wallet")
- a new surge_multiplier column appears that isn't in the schema

The csv module is used instead of pandas so every other value is copied as is
(pandas would turn integer columns with blanks into floats and add extra anomalies).
"""

import csv
import os

SOURCE = os.path.join("data", "serving", "data.csv")
TARGET = os.path.join("data", "serving_drifted", "data.csv")

with open(SOURCE, newline="") as f:
    reader = csv.DictReader(f)
    columns = [c for c in reader.fieldnames if c != "trip_start_day"] + ["surge_multiplier"]
    rows = list(reader)

for i, row in enumerate(rows):
    del row["trip_start_day"]
    if i % 3 == 0:
        row["payment_type"] = "Mobile Wallet"
    row["surge_multiplier"] = "1.5"

os.makedirs(os.path.dirname(TARGET), exist_ok=True)
with open(TARGET, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} drifted serving rows to {TARGET}")
print("Run the pipeline on it with:")
print(f'  python pipeline.py --serving {TARGET} --note "drifted serving data"')
