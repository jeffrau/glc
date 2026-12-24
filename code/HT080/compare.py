import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "edf9655aac0ab8b7b5dc9686574e814118f72bfbb3f8c0da501994674f08df60"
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


"""Remove the Curie factor, then restore the integer convention of Eq. (2)."""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    series = json.load(f)
with open("reference.csv") as f, open("comparison.csv", "w", newline="") as out:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(out, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        spin, n = row["model"], int(row["power"])
        s = Fraction(spin)
        value = series[spin][n+1]
        a = Fraction(value)*3*(2*s+1)**n*factorial(n)/(s*(s+1))
        actual = a if s == Fraction(1, 2) else float(a)
        residual = actual - int(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
