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
    "reference.csv": "4d23d9656b24573e8574453a891fef38616ae5e3e8e07ea2e8a2a2293dcdf521"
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

from decimal import Decimal, getcontext
getcontext().prec = 80
r = curves["unit"][0]
series = {"S": r.entropy().increments, "Cv": r.heat_capacity().increments,
          "chi_t": r.susceptibility("z").increments}

results = []
for row in targets:
    key, obs, n = row["model"], row["channel"], int(row["power"])
    r, index = curves[key]
    j = index[float(row["temperature"])] if row["temperature"] else None

    cycles = int(row["parameter"])
    values = []
    total = Decimal(0)
    for layer in series[obs][:n]:
        total += Decimal(layer[j])
        values.append(total)
    values = values[-(2*cycles+1):]
    previous = [Decimal(0)] * len(values)
    for step in range(2*cycles):
        new = [previous[k+1]+1/(b-a) for k,(a,b) in enumerate(zip(values, values[1:]))]
        previous, values = values, new
    actual = values[0] * (2 if obs == "chi_t" else 1)

    actual = float(actual)
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
