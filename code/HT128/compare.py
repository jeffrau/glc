import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1793d5e2f50c49e93c19ca9ecf632d78f41f004e86d65fcf44d0e9e92011ad81"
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


"""Compare ħ⁶ times the longitudinal sixth moment, in units of J₊⁶."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    moments = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
assert set(moments) == {r["model"] for r in rows}
for r in rows:
    actual = moments[r["model"]]
    residual = actual - float(Fraction(r["source"]))
    status = "match" if abs(residual) <= float(r["tolerance"]) else "outside"
    r.update(actual=actual, residual=residual, status=status)
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
