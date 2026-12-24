import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4eb09befa11d96efdab1c318c65832a90a2e3da472639a599f385dd62908b68a"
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

import math
from fractions import Fraction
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

finite = data["cells"]
import numpy as np

# Zero field. Conditioning on a shared spin factors the partition function
# across a cut vertex. Only the listed nonseparable shapes need weights.
with open("shapes.json") as f:
    shapes = json.load(f)
with open("cells.json") as f:
    temperatures = json.load(f)["temperatures"]["sq"]
weights = {}
increment = np.zeros((15,len(temperatures)),dtype=np.longdouble)
for name,n,count,job,children in shapes:
    heat = np.array(finite[job][2],dtype=np.longdouble)
    weights[name] = heat-sum(mult*weights[k] for k,mult in children)
    increment[n-1] += count*weights[name]
sums = increment.cumsum(0)
square = {"site14":sums[13], "site15":sums[14]}

# Wynn epsilon sequence, each cycle removes two initial entries.
prev, seq = np.zeros_like(sums), sums
with np.errstate(divide="ignore",invalid="ignore"):
    for i in range(1,11):
        prev,seq = seq,prev[1:len(seq)]+1/np.diff(seq,axis=0)
        if i in (8,10):
            square["wynn"+str(i//2)] = seq[-1]

results = []
for row in targets:
    key, obs, n = row["model"], row["channel"], int(row["power"])
    if key == "squareIsing":
        actual = square[row["observable"]][temperatures.index(float(row["temperature"]))]
        if not np.isfinite(actual):
            raise ValueError("Nonfinite transformation")
    else:
        r, index = curves[key]
        j = index[float(row["temperature"])] if row["temperature"] else None
    
        if obs in ("translated","representatives","solves"):
            actual = next(a[obs] for a in r.plan.orders if a["order"] == n) / int(row["parameter"])
        else:
            actual = series[key, obs][n][j]
    
    actual = float(actual)
    residual = actual - float(Fraction(row["source"]))
    if obs in ("translated","representatives","solves"):
        residual = Fraction(actual)-Fraction(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
