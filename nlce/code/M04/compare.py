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
    "reference.csv": "109c86868dea013426fc24ea1e89a6d1d4ed54307a84b2296df8820ee1851aa1"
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
curves = {}
for key, record in data.items():
    if key == "cells":
        continue
    r = glc.NLCEResult(record)
    curves[key] = r, {t:j for j,t in enumerate(r.temperatures)}
series = {}
for key,(r,index) in curves.items():
    series[key, "energy"] = dict(zip(r.orders, r.energy.values))
    series[key, "entropy"] = dict(zip(r.orders, r.entropy().values))
    series[key, "heat_capacity"] = dict(zip(r.orders, r.heat_capacity().values))

results = []
for row in targets:
    key, obs, n = row["model"], row["channel"], int(row["power"])
    r, index = curves[key]
    j = index[float(row["temperature"])] if row["temperature"] else None

    if obs in ("translated","representatives","solves"):
        actual = next(a[obs] for a in r.plan.orders if a["order"] == n) / int(row["parameter"])
    else:
        actual = series[key, obs][n][j]

    actual = float(actual)
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
