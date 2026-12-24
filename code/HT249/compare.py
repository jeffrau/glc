import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "0f12eb745289cd3301031f2fbfc9049dd5bfee8989840538b52cb5d77ee78959"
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

"""Taylor coefficients from two Chebyshev grids at fixed temperature and onsite energies."""
import json, csv
import numpy as np
from numpy.polynomial import chebyshev as ch

raw = json.load(open("result.json"))
data = {}
for key, grids in raw.items():
    samples = []
    for size in [14,18]:
        radius, x, y = map(np.array,zip(*[g[1:] for g in grids if g[0]==size]))
        radius = radius[0]
        coeffs = np.linalg.solve(ch.chebvander(x/radius,size-1),y)
        power = 5 if key == "rung" else 3
        samples.append([ch.cheb2poly(c)[:power+1]*(t/radius)**np.arange(power+1)
                        for t,c in zip([1,2],coeffs.T)])
    spread = np.max(np.abs(np.subtract(*samples)),axis=0)
    print(key, "grid spread", spread)
    for t,c in zip([1,2],samples[1]):
        data[f"{key},{t}"]=c
rows = list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        value=data[row["model"]][int(row["power"])]
        diff=value-float(row["source"])
        w.writerow(dict(row,actual=value,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
