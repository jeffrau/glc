import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "dbd84ac026c594fa507875df8887a5540d6f9f8132dfe181d173dcaa04c4c237"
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


"""Table I. Recover the integer numerators in Eq. (4), with a=J₂ and b=J₁."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def fit(grid, degree):
    # At a=0, the last coefficient is known.
    # Remove that term before interpolating the remaining powers of b/a.
    top = grid[0,1]
    if degree == 0:
        return [top]
    points = [(F(b,a),(v-top*b**degree)/a**degree) for (a,b),v in grid.items() if a]
    x,q = zip(*points[:degree])
    p = list(q)
    for k in range(1,degree):
        for j in range(degree-1,k-1,-1):
            p[j] = (p[j]-p[j-1])/(x[j]-x[j-k])
    q = [p[-1]]
    for j in reversed(range(degree-1)):
        q = [a-x[j]*b for a,b in zip([p[j]]+q,q+[0])]
    q.append(top)
    for (a,b),v in grid.items():
        y = sum(c*a**(degree-k)*b**k for k,c in enumerate(q))
        assert abs(y-v) < F(1,10) * max(abs(a),abs(b))**degree
    return q

values = {}
for n in range(11):
    # The variance of total Sz per spin is the dimensionless susceptibility.
    grid = {(a,b): F(chi[n])*4**(n+1)*factorial(n) for a,b,chi in data}
    poly = fit(grid,n)
    values["triangle","c",n] = [float(v) for v in poly]

for row in rows:
    name,k = row["observable"].split("_")
    actual = values[row["model"],name,int(row["power"])][int(k)]
    residual = actual-F(row["source"])
    row.update(actual=actual,residual=residual,
               status="match" if abs(residual)<=F(row["tolerance"]) else "outside")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
