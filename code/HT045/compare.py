import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c0a6ecc620216ec45431d3fec6e002c8e13d6bd102f6648138c8f6af28fab599"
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


"""Appendix Tables A1–A2. The printed index n multiplies K to power n+1."""
import csv, json, math
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    name, k = row["model"], int(row["power"])
    terms = []
    for entry in data[name]:
        a, b = entry["delta"][:2]
        r2 = a*a + b*b + (a*b if name == "triangle" else 0)
        terms.append(r2**(int(row["observable"][1:])//2) * entry["coefficients"][k][0])
    actual = math.fsum(terms)
    diff = actual - float(row["source"])
    row.update(actual=actual, residual=diff, status="match" if abs(diff) <= float(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
