import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ed094c533418a372af2bb327babec5127c9469749304545800e2d697d4643ded"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    n = int(row["power"])
    increments = data[row["setting"]]
    if row["model"] == "undiluted":
        actual = sum(increments[:n+1])  # Singleton at bond order zero
    elif row["model"] == "ratios":
        actual = increments[n-1] / increments[n-2]
    else:
        # Independent site occupations. Missing any vertex cancels the connected weight.
        actual = sum(0.5**size * w for size, w in enumerate(increments[:n], 1))
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    check = increments[0] if row["observable"] == "f1b_n1" else -actual if row["model"] == "half" else ""
    results.append(dict(row, actual=actual, residual=delta, status=status, singleton_or_reversed=check))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
