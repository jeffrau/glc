import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8ac62b3650a7324c2330e25f1ca28373080d958570cf29e201b6506f59fc4e2d"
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


"""Equal-time Pauli moments per site. Y₂ is minus half the fourth cumulant."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    n = int(row["power"])
    name = row["observable"]
    actual = F(data[row["model"] + "_" + name][n])
    if name == "Y2":
        # Integer XY exchange matrices. A connected order n term acts on at most n+1 spins.
        scale = 2**(n+2) * factorial(n)
        raw = -actual / 2
        actual = F(round(scale * raw), scale)
        assert abs(actual - raw) < F("1e-16")
    diff = actual - F(row["source"])
    status = "match" if abs(diff) <= F(row["tolerance"]) else "mismatch"
    row.update(actual=str(actual), residual=str(diff), status=status)
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
