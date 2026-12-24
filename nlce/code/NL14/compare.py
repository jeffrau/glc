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
    "reference.csv": "75318b79ffd2786b2494b1c21e415189edfed331e308ad74bc72323f95c44f35"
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


import json, csv
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

with open("trees.json") as f:
    spec = json.load(f)

def evaluate(model,quantity,n,h):
    j = spec["fields"].index(h)
    # Per fcc cell there are four spins and two tetrahedra.
    moment = quantity=="mx"
    total = float(moment)
    weights = {}
    for name,t in spec["trees"].items():
        if t["order"]>n:
            continue
        x,*cuts = data[name][j]
        if moment:
            weight = x-t["sites"]  # Each free Pauli spin contributes one.
        else:
            weight = sum(len(orbit)*s for orbit,s in zip(t["tetrahedron_orbits"],cuts))
        weight -= sum(a*weights[b] for b,a in t["subtract"].items())
        weights[name] = weight
        total += weight*t["placements_per_FCC"]/(4 if moment else 2)
    return total

results = []
for row in targets:
    actual = evaluate(row["model"],row["observable"],int(row["power"]),float(row["x"]))
    delta = actual-float(row["source"])
    results.append(dict(row,actual=actual,residual=delta,
                        status="match" if abs(delta)<=float(row["tolerance"]) else "mismatch"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
