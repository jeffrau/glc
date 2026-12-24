import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "abbc47bd80b90b73f0e15315bb2abb611fadacfa4cadcbe6ddbff535e0d3cf96"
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
from fractions import Fraction

with open("result.json") as f:
    series = json.load(f)["series"]["susceptibility_0_0_per_site"]["coefficients"]
    if len(series) != 11:
        raise ValueError("Expected susceptibility through degree ten")
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    value = 4 * Fraction(series[int(row["power"])+1])
    difference = value - Fraction(row["source"])
    row.update(actual=value, residual=difference, status="match" if difference == 0 else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
