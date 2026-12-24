import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "25affc25d7911441b0d1be0b02295bbdaef463ea57e1fa7c3ee1caac229999a1"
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


"""Eq. (3), coefficients of β^n h^m in log Z per site at J=1."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("field.json") as f:
    pol1 = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# The authors' pol1 is expressed in θ². Expand θ = tanh(βh/2) by differentiation.
theta = [F(0)]
for k in range(16):
    square = sum(theta[i]*theta[k-i] for i in range(k+1))
    theta.append((F(k==0)-square)/(2*(k+1)))
powers = [[F(1)]+[F(0)]*16]
for _ in range(16):
    powers.append([sum(theta[i]*powers[-1][k-i] for i in range(k+1)) for k in range(17)])

def fit(nodes, samples):
    # Newton divided differences, followed by conversion to powers.
    p = list(map(F,samples))
    for k in range(1,len(p)):
        for j in range(len(p)-1,k-1,-1):
            p[j] = (p[j]-p[j-1])/(nodes[j]-nodes[j-k])
    q = [p[-1]]
    for j in reversed(range(len(p)-1)):
        q = [a-nodes[j]*b for a,b in zip([p[j]]+q,q+[0])]
    return q

grid = {n: fit([i*i for i in range(7)], [z[n] for z in data["field"]]) for n in range(2,13)}
for row in rows:
    n, m = int(row["power"]), int(row["observable"][3:])
    j = n-m
    source = theta[n-1]/(2*n) if j==0 else sum(
        F(v[j],3*(-4)**j*factorial(j))*powers[2*k][m] for k,v in enumerate(pol1) if 2*k<=m)
    assert source == F(row["source"])
    if n <= 12:
        actual = grid[n][m//2]
    elif n == 13 and m <= 2:
        actual = F(data["log_z"][n]) if m==0 else F(data["chi"][n-1])/2
    else:
        actual = F(data["exchange"][j][n])/factorial(j)
    residual = actual-source
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= F(row["tolerance"]) else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
