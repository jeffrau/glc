import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "74ef9521eb6fc2db2ea110087066e3b687720ce2d73c1fbef8debc774cf28789"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json, math
from fractions import Fraction
import glc

with open("result.json") as f:
    data = json.load(f)
values = {}

point, = glc.Result(data).band_branches([[0,0]])
branch, = point["branches"]
assert point["known_order"]==5 and branch["multiplicity"]==3
for n, c in enumerate(branch["energy"]):
    values["cavo_meta","gap",n] = c

with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
rows = []
for row in refs:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    residual = float(actual) - float(Fraction(row["source"]))
    assert math.isfinite(residual)
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    rows.append(dict(row, actual=actual, residual=residual, status=status))
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
