import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['printed', 'source'])
inventory = {
    "reference.csv": "67ce556c860072b512f85c7c053cf82777997565a64e4839baffe9c180969521"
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

import numpy as np
from numpy.polynomial import chebyshev as ch
from math import exp, cosh

# For Table 1, each list in printed is a row of fixed j starting at
# j=0. Positive m descend from n+1 for j=0 and from n otherwise.
for row in targets:
    if row["observable"] != "f":
        continue
    n = int(row["power"])
    beta = int(row["model"].split(",")[-1])
    t = beta/2
    value = 0
    for j, entries in enumerate(json.loads(row["printed"])):
        for index, coefficient in enumerate(entries):
            m = n + (j==0) - index
            pair = exp(m*t) + ((-1)**(n+j+1)*exp(-m*t) if m else 0)
            value += coefficient*t**j*pair
    a = 2*value/(beta*(1+2*cosh(t)))**(n+1)
    assert abs(float(row["source"])-a) < 1e-9


# Count oriented self-avoiding paths starting at the origin.
from itertools import product
paths = {}
for lat, length2 in [("sc",1), ("bcc",3), ("fcc",2)]:
    steps = [d for d in product((-1,0,1), repeat=3) if sum(x*x for x in d)==length2]
    walks = [((0,0,0),)]
    paths[lat] = [1]
    for n in range(1,6):
        walks = [w+(q,) for w in walks for d in steps
                 if (q := tuple(a+b for a,b in zip(w[-1],d))) not in w]
        paths[lat].append(len(walks))
    print(lat,paths[lat])

values = {}
for model, series in data["cold"].items():
    if model in data["levels"]:
        extended = data["levels"][model]
        np.testing.assert_allclose(series, extended[:len(series)], rtol=1e-12)
        series = extended
    for n, chi in enumerate(series):
        values[model,"b",n] = chi/2

# Use GLC site increments through n+1 sites for the coefficient of (βJ)^n.
# At the last power only, complete n-site data with the leading weight on
# n+1 sites. A tree must have a probe on every leaf, hence is a path.
# Static time integrals on a path factor into n+1 one-site responses.
for model, grids in data.items():
    if model in ("cold", "levels"):
        continue
    lat, spin = model.split(",")
    for k, beta in enumerate((1,2,5,10)):
        checks = []
        for grid in grids:
            y = np.asarray(grid["samples"])[:,:,k]/beta
            a = [y[0,0]]
            differences = []
            for n in range(1,y.shape[1]+1):
                def coefficient(size):
                    samples = y[:,:size].sum(axis=1)
                    fit = ch.chebfit(grid["nodes"], samples-samples[0], len(samples)-1)
                    return np.pad(ch.cheb2poly(fit),(0,n))[n]/(beta*grid["span"])**n
                extension = coefficient(n) + paths[lat][n]*a[0]**(n+1)
                if n < y.shape[1]:
                    a.append(coefficient(n+1))
                    differences.append(a[n]-extension)
                else:
                    a.append(extension)
            print(model,beta,"path check",differences)
            checks.append(a)
        print(model,beta,"grid change",np.ptp(checks,axis=0))
        for n,value in enumerate(checks[-1]):
            values[model+","+str(beta),"a" if lat=="fcc" else "f",n] = value

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
