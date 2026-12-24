import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "dc41b254f16146c2f0b93e633c296b5f59ea7b8423e4fede3cf2f42bc322827f"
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
    pure = "kagome" in row["observable"]
    tag = (key, n, series, method, pure)
    if tag not in projections:
        grid = run.susceptibility("z") if series=="chi" else run.entropy() if series=="S" else run.heat_capacity()
        if method.startswith("wynn"):
            grid = grid.wynn(cycles=int(method[-1]))
        y = grid.at_order(n)
        if run["sites_per_cell"]==3 and not pure:
            # Restore the fourth, free spin in the kagome limit.
            y = [(3*u+(1/(4*t0) if series=="chi" else 0))/4 for u,t0 in zip(y,index[key])]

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
