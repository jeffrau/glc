import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1e9ea6e0c7c543e77a3719e1cbad77c61ea93a3fb67f652a28ca19612c7c9e3f"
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

# Susceptibility per rung, intraplane vector structure factor, unscaled second moment.
for name, factor, series in zip(["chi", "S", "xi"], [2, 3, 4], data):
    assert len(series) == 7
    for n, c in enumerate(series):
        values["bilayer",name,n] = factor*c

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
