import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['printed', 'source'])
inventory = {
    "reference.csv": "d1b7683e1ee1f6e57276b7ee5dc81ee365f61abff95e07a81aa422c49c83086f"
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
from fractions import Fraction
from math import factorial

def polynomial(x,y,n):
    # Pauli products have normalized traces 0, ±1 or ±i. Integral
    # Hamiltonian coefficients make n! times the series integral.
    result = [Fraction(0)]*len(x)
    for i,xi in enumerate(x):
        term = [Fraction(round(y[i]*factorial(n)),factorial(n))]
        for j,xj in enumerate(x):
            if i == j:
                continue
            term = [(a-b*xj)/(xi-xj) for a,b in zip([0]+term,term+[0])]
        result = [a+b for a,b in zip(result,term)]
    return [float(c) for c in result]

# At degree n, spin reversal gives a polynomial in slope².
# There is no pure-field term since the Pauli self correlation is one.
values = {}
for lat in ("chain","sc","bcc","fcc"):
    zero = data[lat+",0"]
    for n, v in enumerate(zero):
        values[lat,"h0",n] = v
    max_error = 0
    for n in range(3,len(data[lat+",1"])):
        degree = (n-1)//2
        y = np.array([v[n] for key,v in sorted(data.items()) if key.startswith(lat+",")])
        x = np.arange(len(y),dtype=float)**2
        matrix = np.vander(x,degree+1,increasing=True)
        # Every set of degree+1 distinct squared slopes gives full rank.
        for hold in range(len(y)):
            other = np.delete(np.arange(len(y)),hold)[:degree+1]
            fit = np.linalg.solve(matrix[other],y[other])
            max_error = max(max_error,abs(matrix[hold] @ fit - y[hold]))
        # Validate the integer reconstruction against every held-out slope.
        coeff = polynomial([j*j for j in range(degree+1)],y,n)
        for hold in range(len(y)):
            other = [j for j in range(len(y)) if j!=hold][:degree+1]
            assert coeff == polynomial([j*j for j in other],y[other],n)
        for j in range(1,degree+1):
            values[lat,"h"+str(2*j),n-2*j] = coeff[j]
    print(lat,"largest omitted-slope error",max_error)

# With one or two exchanges, parity leaves only oriented paths of
# distinct links. The chain contains two paths of either length per site.
for lat,z in (("sc",6),("bcc",8),("fcc",12)):
    diffs = []
    for r,count in ((1,z),(2,z*(z-1))):
        for h in ("h0","h2","h4","h6","h8"):
            scaled = values["chain",h,r]*count/2
            key = lat,h,r
            if key in values:
                diffs.append(values[key]-scaled)
            else:
                values[key] = scaled
    print(lat,"largest path check",max(map(abs,diffs)))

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
