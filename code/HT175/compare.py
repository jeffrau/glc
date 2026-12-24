import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "214721206f05af1b55558362021933f0ed558e9560d0b505742f7b986ada2e8f"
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


"""Tsuboi Eqs. (4.4)–(4.9), t = J/T. The spin label s equals 2S."""
from fractions import Fraction
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for spin,(z,chi) in data.items():
    assert abs(chi[3]) < 2e-13  # The quadratic term of Tχ is absent.
for r in rows:
    z,chi = data[r["model"]]
    n = int(r["power"])
    value = n*(n-1)*z[n] if r["observable"]=="C" else chi[n+1]
    diff = value - float(Fraction(r["source"]))
    r.update(actual=value, residual=diff, status="match" if abs(diff)<=float(r["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
