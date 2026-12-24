import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "97ea7740ad6cef363e9d1e8fdde05c9de21505ee507e3634d5b00f6e100c7845"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

from math import exp, tanh, cosh, sinh
values = {}
for name, (T, first, second, J, g, h) in data.items():
    scale = 1000*6.02214076e23*g*9.2740100783e-24
    for t, a, b in zip(T, first, second, strict=True):
        single = tanh(h/(2*t))/2
        pair = 2*sinh(h/t)/(exp(J/t)+1+2*cosh(h/t))
        assert abs(a-single) < 2e-12 and abs(b-(single+3*(pair-2*single))) < 2e-12
        values[name, t] = (a+b)*scale/2
results = []
for row in targets:
    actual = values[row["model"], float(row["x"])]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
