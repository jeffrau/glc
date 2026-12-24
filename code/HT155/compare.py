import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8997b1bf206b2f94a726c7be0e9a8e77c7146c76dcc7cf4fc08b1c3beec45116"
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


"""Page 3, thermal polynomials evaluated at X = S(S+1)."""
from fractions import Fraction
import json, csv

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    lattice, spin = row["model"].split(",")
    z = dict(fcc=12, bcc=8, sc=6, tri=6, square=4)[lattice]
    X = Fraction(spin)*(Fraction(spin)+1)
    chi, heat = data[row["model"]]
    value = (3*Fraction(heat[8])/(2*z*X**2) if row["observable"] == "C"
             else 3*Fraction(chi[8])/X)
    diff = value-Fraction(row["source"])
    row.update(actual=value, residual=diff, status="match" if abs(diff)<=Fraction(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
