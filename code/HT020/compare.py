import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "85a5da8da4b815e2606ba16dbabc2ef8502962693b975954bf05ee249c4ef148"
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


"""Eq. (2). Extract the coefficients of β²(J₁², J₁J₂, J₂²) per spin."""
import csv
import json
from fractions import Fraction as F

with open("result.json") as f:
    raw = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# At J₁=1 the second difference is twice the coefficient of J₂².
heat = {(F(a), F(b)): F(c[2]) for a,b,c in raw if len(c) == 3}
q1, q2, q3 = (heat[1,b] for b in (1,2,3))
diag = (q3 - 2*q2 + q1)/2
cross = q2 - q1 - 3*diag
axial = q1 - cross - diag
assert cross == 0
a, b = F(5,4), F(119,20)
assert heat[a,b] == a*a*axial + b*b*diag

values = {"Cv J1^2": axial, "Cv J2^2": diag}
for row in rows:
    assert row["model"] == "square J1-J2" and row["power"] == "2"
    actual = values.pop(row["observable"])
    diff = actual - F(row["source"])
    row.update(actual=str(actual), residual=str(diff),
               status="match" if abs(diff) <= F(row["tolerance"]) else "outside")
assert not values
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
