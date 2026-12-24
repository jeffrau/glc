import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "27b4fefaf567519328f460d8906cb0d6d0a6c0be96245f2c98d3c22239919d17"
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


"""Recover exchange polynomials L₀, L₂, L₄ using the factors in Eqs. (12) and (13)."""
import csv
import json
import re
from collections import defaultdict
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def fit(nodes, samples, stage="both"):
    # Finish all divided differences before changing basis on the lower set.
    p = list(map(F,samples))
    if stage != "powers":
        for k in range(1,len(p)):
            for j in range(len(p)-1,k-1,-1):
                p[j] = (p[j]-p[j-1])/(nodes[j]-nodes[j-k])
    if stage == "differences":
        return p
    q = [p[-1]]
    for j in reversed(range(len(p)-1)):
        q = [a-nodes[j]*b for a,b in zip([p[j]]+q,q+[0])]
    return q

# Interpolate one coordinate at a time. Each line in the lower set starts at zero.
def tensor(n):
    grid = {tuple(map(int,k.split("_"))): F(v[n]) for k,v in data["kagome"].items()}
    for stage in ("differences","powers"):
        for axis in range(3):
            lines = defaultdict(list)
            for point in sorted(grid):
                lines[point[:axis]+point[axis+1:]].append(point)
            for line in lines.values():
                nodes = [p[axis]**(2 if axis==2 else 1) for p in line]
                grid.update(zip(line,fit(nodes,[grid[p] for p in line],stage)))
    assert all(i+j+2*k<=n or not v for (i,j,k),v in grid.items())
    return grid

series = {n: tensor(n) for n in range(1,9)}
mixed = {}
for pair in ("12","1d","2d"):
    for h in ([4] if pair=="12" else [0,2,4]):
        n = 9-h
        vals = {}
        for label,z in data["mixed"].items():
            shells,x,y = label.split(",")
            if shells==pair:
                vals[int(x),int(y)] = F(z[h//2][9])*2**h*factorial(n)
        # Remove the y^n term and solve the homogeneous polynomial in y/x.
        top = vals[0,1]
        pts = [(F(y,x),(v-top*y**n)/x**n) for (x,y),v in vals.items() if x]
        q = fit(*zip(*pts[:n]))+[top]
        assert all(sum(c*x**(n-i)*y**i for i,c in enumerate(q))==v for (x,y),v in vals.items())
        mixed[pair,h] = q

for row in rows:
    h,b,d = map(int,re.fullmatch(r"L(\d+)_J2_(\d+)_Jd_(\d+)",row["observable"]).groups())
    n = int(row["power"])
    scale = factorial(n)*2**h
    if n+h<=8:
        actual = series[n+h][b,d,h//2]*scale*factorial(h)
    elif d==n:
        q = fit([i*i for i in range(7)],[v[n+h] for v in data["diagonal"]])
        actual = q[h//2]*scale*factorial(h)
    elif b+d==0 or b==n:
        actual = F(data["axes"]["2" if b else "1"][h//2][n+h])*scale
    else:
        pair = "12" if not d else "2d" if b else "1d"
        assert n+h==9 and (not d or not b or n==b+d)
        actual = mixed[pair,h][d or b]
    if d==n and n+h<=8:
        q = fit([i*i for i in range(7)],[v[n+h] for v in data["diagonal"]])
        assert q[h//2]*scale*factorial(h)==actual
    residual = actual-F(row["source"])
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= F(row["tolerance"]) else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
