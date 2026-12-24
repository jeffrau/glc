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
    "reference.csv": "e6b38874d63fb8dd06ad54b08cff645b9c83d4890039ecaa090ea485d0ea4055"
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

import numpy as np
from numpy.polynomial import chebyshev as cheb

def ratio(a):
    return (7*a[7]/a[6] - 5*a[5]/a[4] + 6*a[6]/a[5] - 4*a[4]/a[3])/4

curves = {}
for name, grids in data["ising"].items():
    curves[name] = []
    for grid in grids:
        beta = np.asarray(grid["betas"])
        nodes = grid["nodes"]
        trace = np.asarray(grid["samples"])
        mu = []
        for j,b in enumerate(beta):
            # A connected n-bond term touches at most n+1 sites.
            a = []
            for n in range(8):
                s = trace[:,:n+1,j].sum(axis=1)/b
                fit = cheb.chebfit(nodes,s,len(nodes)-1)
                a.append(cheb.cheb2poly(fit)[n]/(grid["span"]*b)**n)
            mu.append(ratio(a))
        curves[name].append((beta,np.array(mu)))

results = []
for row in targets:
    name, mode = row["model"].split(",")
    d = float(row["x"])
    if not d:
        actual = ratio(data["base"][row["model"]][1:])
        change = 0
    else:
        assert mode == "0"
        estimates = []
        for beta,mu in curves[name]:
            # Solve D/J = x μ(x) by local cubic interpolation in x=βD.
            assert np.all(np.diff(beta*mu)>0)
            k = np.searchsorted(beta*mu,d)
            assert 0<k<len(beta)
            start = min(max(0,k-2),len(beta)-4)
            sl = slice(start,start+4)
            fit = np.polynomial.Polynomial.fit(beta[sl]*mu[sl],mu[sl],3)
            estimates.append(fit(d))
        actual = estimates[-1]
        change = abs(actual-estimates[0])
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status,grid_change=change))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
