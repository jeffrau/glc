import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e047fbdb901282d23f6d9ca094d131c96a6c6a962fd150a3b6b063133b5b8d12"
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


"""Compare ordinary series coefficients at identical powers."""
import csv, json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    series = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    if observable == 'vortex':
        value = Fraction(int(n == 0), 2) - (n+1)*Fraction(series['logZ'][n+1])/4
    else:
        a,b,c,d = [v[n] for v in series['correlations']]
        value = (12*(n == 0) - 30*a + 12*b + 3*c - 9*d)/32
    expected = Fraction(row["source"])
    tol = Fraction(row["tolerance"])
    if tol == 0:
        value = Fraction(value)
        residual = value - expected
    else:
        value = float(Fraction(value))
        residual = value - float(expected)
    row.update(actual=str(value), residual=str(residual),
               status="match" if abs(residual) <= tol else "outside")
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
