import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "05cbbfeeec1073ccf474edd962746c523d173cac0edc3ae01f0868b26dcc989d"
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

import math, csv, json
from fractions import Fraction

import csv, json
from fractions import Fraction

bands = json.load(open("result.json"))
if [p["q"] for p in bands] != [[0,0],[0.5,0],[1/3,-1/3],[0.17,0.31]]:
    raise ValueError("Missing or unexpected momentum")
values = {}
for point in bands:
    assert point["known_order"] == 2
    pair = sorted(point["branches"], key=lambda b: b["energy"][1])
    for label, branch in zip(("lower","upper"), pair, strict=True):
        assert branch["multiplicity"] == 3
        for n, x in enumerate(branch["energy"]):
            assert abs(x-values.setdefault((label, n), x)) < 2e-12

with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
assert len(refs) == len(values)
with open("comparison.csv","w") as f:
    writer = csv.DictWriter(f, fieldnames=list(refs[0])+["actual","residual","status"])
    writer.writeheader()
    for r in refs:
        x = values[r["observable"], int(r["power"])]
        delta = x - float(Fraction(r["source"]))
        writer.writerow(dict(r,actual=x,residual=delta,status="match" if abs(delta)<=float(r["tolerance"]) else "disputed"))
