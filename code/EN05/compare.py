import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1c32fdf5368ac9e26bb8b7ffac0746d1f75d5904041b0eecf8dc1a88af385de6"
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


import csv
import json
import glc

with open("result.json") as f:
    results = {k: glc.NLCEEntanglement(v) for k,v in json.load(f).items()}
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    q = r["quantity"]
    calc = results[q + r["h"]]
    assert calc.codimension == (2 if q == "corner" else 1)
    n = int(r["cutoff"])
    assert n <= calc.order
    v = calc.entropy(index=int(r["alpha"])).at_order(n)[0]
    paper = float(r["source"])
    delta = v - paper
    # The two-corner convention is a diagnostic only.
    r.update(actual=v, residual=delta, status="match" if abs(delta) <= float(r["tolerance"]) else "outside",
             two_corner_residual=2*v-paper if q == "corner" else "")
with open("comparison.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
