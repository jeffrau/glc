import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "656567518a648a3bea1b9e70fdc6d6be5c5c15414fa3209292af1b71cad70eaa"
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

from fractions import Fraction as F
from functools import cache
import math

def interpolate(x, y):
    # Lagrange interpolation in ascending powers.
    out = [0]*len(x)
    for i, a in enumerate(x):
        p = [y[i]]
        for b in x:
            if a != b:
                p = [(u-b*v)/(a-b) for u,v in zip([0]+p,p+[0])]
        out = [u+v for u,v in zip(out,p)]
    return out

# BCC primitive translations to Cartesian coordinates, then lattice symmetry.
moments = {}
with open("result.json") as f:
    data = json.load(f)
for label, rows in data.items():
    lattice, spin, z = label.split(",")
    for row in rows:
        a,b,c = row["delta"]
        xyz = (-a+b+c,a-b+c,a+b-c) if lattice == "bcc" else (a,b,c)
        key = "".join(map(str,sorted(map(abs,xyz),reverse=True)))
        vals = [F(re) for re,im in row["coefficients"][::2]]
        if any(im != 0 for re,im in row["coefficients"]):
            raise ValueError("Complex moment")
        index = lattice,key,F(spin),F(z)
        if moments.setdefault(index,vals) != vals:
            raise ValueError("Inequivalent displacements")

@cache
def exchange(lattice, key, spin, n):
    # Moment n has at most n−2 powers of longitudinal exchange.
    z = [F(i,2) for i in range(5 if n==8 else 4)]
    v = [moments[lattice,key,spin,r][n//2] for r in z]
    d = max(1,n//2)
    c = interpolate([r*r for r in z[:d]],v[:d])
    for r,y in zip(z[d:],v[d:]):
        if not math.isclose(sum(a*r**(2*i) for i,a in enumerate(c)),y,abs_tol=1e-8,rel_tol=1e-12):
            raise ValueError("Exchange interpolation")
    return c+[F(0)]*(4-len(c))

def coefficient(lattice, key, spin, n, obs):
    if obs=="total":
        return moments[lattice,key,spin,1][n//2]
    return exchange(lattice,key,spin,n)[int(obs[1:])//2]

def prediction(row):
    lattice,key,*power = row["model"].split(",")
    n,obs = int(row["power"]),row["observable"]
    key = key.ljust(3,"0")
    if not power:
        return coefficient(lattice,key,F(1,2),n,obs)
    # For n>0 divide out u², u=S(S+1)/3. The remaining degree is n/2−1.
    spins = [F(i,2) for i in range(1,5)]
    u = [s*(s+1)/3 for s in spins]
    low,d = (2,n//2) if n else (1,1)
    y = [coefficient(lattice,key,s,n,obs)/x**low for s,x in zip(spins,u)]
    c = interpolate(u[:d],y[:d])
    for x,v in zip(u[d:],y[d:]):
        if not math.isclose(sum(a*x**i for i,a in enumerate(c)),v,abs_tol=1e-8,rel_tol=1e-12):
            raise ValueError("Spin interpolation")
    return c[int(power[0][1:])-low]

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    actual = prediction(row)
    delta = actual - F(row["source"])
    row.update(actual=float(actual),residual=float(actual)-float(F(row["source"])),
               status="match" if abs(delta)<=F(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
