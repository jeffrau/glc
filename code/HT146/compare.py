import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5505935698fe1f82aab47383d381fe43586296e5e57648499d65268f76f5ac39"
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


"""Clean spin-half model, J₁=1. Second moment on p. 3287 and fourth from the Appendix."""
import csv
import json
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    m0,m2,m4,_ = data[row["model"]]
    assert abs(m0-.25)<1e-13
    # The source gives M₂ up to 2X². The fourth moment includes its spin trace.
    actual = {"geometry":m2/(2*m0**2), "fourth":m4}[row["observable"]]
    diff = actual - float(row["source"])
    status = "match" if abs(diff)<=float(row["tolerance"]) else "mismatch"
    row.update(actual=actual,residual=diff,status=status)
with open("comparison.csv","w",newline="") as f:
    out=csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
