import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2d15bc43b7bfc3161ce0d936d9eecc76052888a6452d7630796176f5c94b1e6a"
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
spreads = {}
without_wynn5 = {}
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
        grid = run.energy if series=="E" else run.entropy() if series=="S" else run.susceptibility("uniform") if series=="chi" else run.heat_capacity()
        if method=="bare":
            y = grid.at_order(n)
        elif method=="Wynn1":
            y = grid.wynn(cycles=1).at_order(n)
        elif method=="Euler3":
            y = grid.euler(start=4).at_order(n)
        else:
            assert method=="avg3" and n==6
            # Mean of both final entries of both transformed sequences.
            curves = [g.at_order(k) for k in (5,6)
                      for g in (grid.wynn(cycles=1), grid.euler(start=4))]
            y = [fsum(sample)/4 for sample in zip(*curves)]
            without_wynn5[tag] = [fsum(sample)/3 for sample in zip(*curves[1:])]
            spreads[tag] = [max(abs(u[i]-v) for u in curves)/abs(v) for i,v in enumerate(y)]
        projections[tag] = y
    if tag in spreads:
        row["relative_spread"] = spreads[tag][j]
    else:
        row["relative_spread"] = ""
    row["omit_wynn5_diagnostic"] = without_wynn5[tag][j] if tag in without_wynn5 else ""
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
