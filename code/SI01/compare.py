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
    "reference.csv": "df01e312b4ebd4c84de1496fd6ff2e7182c336d61dc0a41c9dddf9c992d67d4e"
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

import math
import numpy as np
from numpy.polynomial import chebyshev as cheb

values = {}
grid = [0,.5,-.5,1,-1,2,-2,1.5,-1.5]
for n in range(1,7):
    h = [data[f"fcc:{r}"]["series"]["susceptibility_per_site"]["coefficients"][n+1] for r in grid]
    a = np.linalg.solve(np.vander(grid[:7], 7, increasing=True), h[:7])
    assert np.allclose(np.polynomial.polynomial.polyval(grid[7:], a), h[7:], rtol=2e-12)
    for k in range(n+1):
        values["fcc",f"R^{k}",n] = a[k]

def expand(row, samples, degree):
    nodes = row["nodes"]
    y = np.array(samples)
    fit = cheb.chebfit(nodes, y-y[0], len(nodes)-1)
    return cheb.cheb2poly(fit)[:degree+1]*(24/row["span"])**np.arange(degree+1)

for sample in data["field"]:
    x,y,r = sample["x"],sample["y"],sample["r"]
    name = f"fcc_{x}_{y}_{r}"
    a = expand(sample, sample["samples"], 3)
    if y:
        q = 2*math.cosh(y)/(math.exp(-x)+2*math.cosh(y))
        p = q*math.tanh(y)
        # Restore the molecular-field shift from p to the full moment.
        a[3] -= 24*(q-p*p)*a[2]
        for n in (2,3):
            values[name,"momentR",n] = a[n]
    else:
        values[name,"heat",2] = a[2]

for small,top in zip(data["six"],data["seven"]):
    a = np.zeros(7)
    for n in range(1,7):
        a[n] = expand(small, np.array(small["samples"])[:,min(n,5)], 6)[n]
    # Only the sixth power can receive a seven-site contribution.
    a[6] += expand(top, np.array(top["samples"])[:,-1], 6)[6]
    for n in range(1,7):
        values["fcc_1.5_0_0.75","finite",n] = a[n]
    print("Fixed crystal field", a[1:])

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
