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
    "reference.csv": "1fc151a3ed06e377c1539d6cddd0c9f4bf6939a0744292813edc78b83bc76db4"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
import glc
from math import fsum,pi,cos
import numpy as np
from numpy.polynomial import Polynomial, Chebyshev
zero, thermal = data

def second_moment(grid, order):
    # Invert the cosine transform on 2n planes and weight each separation by its square.
    n = len(grid) - 1
    return fsum(
        (0.25 if j in (0, n) else 1) * grid[j][order] *
        fsum((1 if u == n else 2) * u**2 * cos(pi*j*u/n) for u in range(1, n+1))
        for j in range(n+1)
    ) * 2 / n


def exponents(grid):
    ratios = [second_moment(grid,i)/grid[0][i] for i in range(1,len(grid))]
    series = glc.Series([r/ratios[0] for r in ratios]).logarithm()
    return [(x*j-1)/2 for j,x in enumerate(series.coefficients)]

values = {}
for name, grid in zero.items():
    # Real cosine probes average to one half away from zero and the zone edge.
    curves = [[v if j in (0,7) else v/2 for v in row] for j,row in enumerate(grid)]
    for n,v in enumerate(exponents(curves),1):
        values[name,n] = v

def normalized(name,g):
    estimates = []
    for h in range(1,7):
        grid = []
        for pair in thermal[name]:
            x, y = np.array(pair[g]).T[[0,h]]
            grid.append(Chebyshev.fit(x,y,len(x)-1).convert(kind=Polynomial).coef[:5])
        estimates.append(exponents(grid)[3])
    v0 = values[name,4]
    return (np.array(estimates[:5])-v0)/(estimates[-1]-v0)

for name in thermal:
    a,b = normalized(name,0),normalized(name,1)
    print(name,a,b)
    assert max(abs(a-b))<0.003
    for angle,v in zip(range(60,10,-10),b):
        values[name,angle] = v

results=[]
for row in targets:
    actual = values[row["model"],int(row["x"] or row["power"])]
    delta = actual-float(row["source"])
    status = "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
