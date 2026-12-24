import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c14620fcc4deabe19fe708d3e19e959033913a47455e2b1cedbd9e38f75a45d5"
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

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
import glc
from math import fsum
from fractions import Fraction

runs = {k:glc.NLCEResult(r) for k,r in data.items()}
index = {k:{t:j for j,t in enumerate(r["input"]["expansion"]["temperatures"])}
         for k,r in data.items()}
values = {}
projections = {}
for row in targets:
    key = row["model"]
    run = runs[key]
    n = int(row["power"])
    assert n in run.orders
    t = float(row["x"])
    j = index[key][t]
    series = row["series"]
    method = row["method"]
    tag = (key, n, series, method)
    if tag not in projections:
        grid = run.heat_capacity() if series=="Cv" else run.entropy()
        if method.startswith("Euler"):
            grid = grid.euler(start=3)
        y = grid.at_order(n)

        projections[tag] = y
    y = projections[tag][j]
    values[key,row["observable"],n,t] = y

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"]), float(row["x"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
