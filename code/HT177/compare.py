import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d6a9fa38b2a891d5e087a68bf54a595fc2b07a0add84569aa0456135fdbe2d46"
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


"""Taylor coefficients of −f/T in the leg exchange divided by T, Eqs. (5)–(6)."""
import csv
import json
import numpy as np
from numpy.polynomial import chebyshev as cheb

with open("result.json") as f:
    temperatures, data, grid_temperatures, curves = json.load(f)
with open("reference.csv") as f:
    all_rows = list(csv.DictReader(f))
refs = [r for r in all_rows if r["observable"]=="free"]
trace = [r for r in all_rows if r["observable"]=="chi"]

values = {}
for h in [0, .75]:
    holdout = [(x, z) for field, n, r, x, z in data if field == h and n == 0]
    for it, T in enumerate(temperatures):
        estimates = []
        for size in [16, 20, 24]:
            grid = [(x, z, r) for field, n, r, x, z in data if field == h and n == size]
            radius = grid[0][2]
            x = np.array([j/radius for j, z, r in grid])
            y = np.array([np.array(z)[:, it] for j, z, r in grid])
            # Remove the isolated rung before fitting. Each column is the sum through that many rungs.
            base = y[0, 0]
            fit = np.linalg.solve(cheb.chebvander(x, size-1), y-base)
            for j, z in holdout:
                assert np.max(abs(base + cheb.chebval(j/radius, fit) - np.array(z)[:, it])) < 2e-10
            c = np.array([np.pad(cheb.cheb2poly(col), (0, 2))[:3] for col in fit.T]) * (T/radius)**np.arange(3)
            c[:, 0] += base
            assert np.max(abs(c[0, 1:])) < 2e-10 and abs(c[2, 1]-c[1, 1]) < 2e-10
            estimates.append(c[-1])
        assert np.max(np.ptp(estimates, axis=0)) < 2e-10
        for power, value in enumerate(estimates[-1]):
            values[f"{h},{T}", power] = float(value)

assert len(values) == len(refs) == 18
trace.sort(key=lambda r: float(r["x"]))
published = np.array([float(r["source"]) for r in trace])
grid=[]
for count in [14,18]:
    x,y=zip(*[(j/w,z) for n,w,j,z in curves if n==count])
    fit=np.linalg.solve(cheb.chebvander(x,count-1),y)
    width=next(w for n,w,j,z in curves if n==count)
    ratio=2.4/(5*13.5*width)
    grid.append(np.array([np.polynomial.polynomial.polyval(ratio,cheb.cheb2poly(col)[:6]) for col in fit.T]))
assert np.max(abs(grid[1]-grid[0])) < 1e-9
assert np.allclose(grid_temperatures,[float(r["x"]) for r in trace],rtol=0,atol=1e-9)
# Note [15] leaves an overall scale free. Anchor it at the highest temperature only.
shape = grid[1]*published[-1]/grid[1][-1]
for row in refs:
    value = values.pop((row["model"],int(row["power"])))
    diff = value - float(row["source"])
    row.update(actual=value,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch")
for row,value,source in zip(trace,shape,published):
    row.update(actual=value,residual=value-source,status="ungraded")
with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,fieldnames=all_rows[0])
    out.writeheader()
    out.writerows(all_rows)
