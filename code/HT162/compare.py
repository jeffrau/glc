import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5c162b18965fc561f3017380162fa4ca3b640fc8ab8d9f66b08de014f2d2d86e"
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


"""Evaluate the moments in Eq. (2) at q = (i/4,0,0) in reciprocal primitive units."""
import csv
import json
from fractions import Fraction
from math import fsum

with open("result.json") as stream:
    data = json.load(stream)
with open("reference.csv") as stream:
    references = list(csv.DictReader(stream))

# Axial symmetry and spin reversal give M(+-) = 2 M(xx).
channels = {"AAzz": (0,0,1), "ABzz": (0,1,1), "AA+-": (2,2,2), "AB+-": (2,3,2)}
comparisons, diagnostic = [], []
for row in references:
    model, i = row["model"].rsplit(",", 1)
    a, b, factor = channels[row["observable"]]
    n = int(row["power"])
    source = float(Fraction(row["source"]))
    for reading, output in [("literal", comparisons), ("without_half", diagnostic)]:
        actual = factor * fsum(
            r["coefficients"][n][0] * (1, 0, -1, 0)[int(i)*r["delta"][0] % 4]
            for r in data[reading][model] if (r["a"],r["b"]) == (a,b)
        )
        residual = actual - source
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        output.append(dict(row, actual=actual, residual=residual, status=status))

for path, rows in [("comparison.csv", comparisons), ("without_half.csv", diagnostic)]:
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
