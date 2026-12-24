import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bf3ebc29dfd3268b8b94a2c40347753734a7bd95132d9943e4622990c28371cb"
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


"""Fig. 1 inset. Extract the continued fraction one level at a time."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    k = int(row["x"])
    assert int(row["power"]) >= 2*k
    series = [4 * Fraction(z[0]) for z in data[row["model"]][:2*k+1:2]]
    assert len(series) == k+1 and series[0] == 1
    # With A(z) = 1/(1 - z Δ B(z)), the coefficients of (1 - 1/A)/z give Δ B.
    for level in range(k):
        product = []
        for n in range(1, len(series)):
            product.append(series[n] - sum(series[j]*product[-j] for j in range(1, n)))
        delta = product[0]
        series = [v/delta for v in product]
    actual = float(delta)
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
