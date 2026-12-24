import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7feef2e2d00f49836aacf7a9bd9054d66884b6f259019c399a21975f8e063968"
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


"""Put the per-spin series into the integer normalization in Tables V–VIII."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    lattice, obs, n = row["model"], row["observable"], int(row["power"])
    # χ = β/4 + … . The coefficient b_n multiplies β^(n+1).
    nu = 4 if lattice in ("pyrochlore","ssc") else 1
    scale = nu * 4**n * factorial(n) * (2 if obs=="b" else 1)
    raw = data[lattice][obs][n + (obs=="b")]
    actual = (float(raw) if lattice=="ssc" else F(raw)) * scale
    residual = actual - int(row["source"])
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
