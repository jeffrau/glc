import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "95f2ef98b9247134d6205020b9ffece8c6bf0434aca48278be4fe8ff361a9c47"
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
    raw = json.load(f)
energy = {k: glc.NLCEResult(raw[k]) for k in ("average", "area")}
corner = {k: glc.NLCEEntanglement(raw["corner_" + k]) for k in energy}
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    k, n = r["model"], int(r["cutoff"])
    assert n <= energy[k].order and n <= corner[k].order
    ell = 1 + n/2 if k == "average" else n**.5
    assert abs(ell - float(r["x"])) < 1e-8
    if r["alpha"]:
        v = corner[k].entropy(index=float(r["alpha"])).at_order(n)[0]
    else:
        v = energy[k].energy.at_order(n)[0]
    delta = v - float(r["source"])
    r.update(actual=v, residual=delta, status="match" if abs(delta) <= float(r["tolerance"]) else "outside")
with open("comparison.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
