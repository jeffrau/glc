import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f2afe7bf8a17fbef3192cdc651fed78855cce9e2ef98caeebf03d0ac5e9a7cef"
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

"""Appendix A. Recover the coefficients of the independent spin and field monomials."""
import csv
import json
from fractions import Fraction as F
import numpy as np

def lagrange(nodes):
    # Columns are the ordinary-power coefficients of the cardinal polynomials.
    columns = []
    for a in nodes:
        poly = [F(1)]
        for b in nodes:
            if b != a:
                poly = np.convolve(poly, [-F(b), F(1)]) / (F(a) - F(b))
        columns.append(poly)
    return np.array(columns).T

with open("result.json") as f:
    raw = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
keys = {(r["model"], r["observable"], int(r["power"])) for r in rows}
assert len(rows) == len(keys) == 148

nodes = [s*(s+1) for s in (0.5, 1, 1.5, 2, 2.5)]
D = [-1, 0, 1, 2]
L, M, N = lagrange(nodes), lagrange(nodes[:3]), lagrange(D)
values, heat, chi = {}, {}, {}
for s, S, c in raw["heat"]:
    x, X = s*(s+1), S*(S+1)
    assert x <= X and len(c) == 12 and (x,X) not in heat
    heat[x,X] = heat[X,x] = c
assert len(heat) == 25

# Divide out xX. At order n each original degree is at most floor(n/2).
for n in range(2,12):
    samples = [[F(heat[x,X][n])/F(x*X) for X in nodes] for x in nodes]
    coeff = L @ samples @ L.T
    for (i,j), a in np.ndenumerate(coeff):
        if max(i,j) >= n//2:
            assert abs(a) <= 2e-10
        elif i <= j:  # C_ND(X,x) is the reflected copy in Eq. (A1).
            values["C", f"x{i+1} X{j+1}", n] = a

for s, S, d, axis, response in raw["chi"]:
    key = s*(s+1), S*(S+1), d, axis
    assert key not in chi and np.shape(response) == (3,5)
    chi[key] = response
assert len(chi) == 120

# D^k multiplies J^(n−1−k). The cross term is twice one mixed derivative.
for axis in ("x", "z"):
    for block, label in enumerate(("gg", "gG", "GG")):
        for n in range(1,5):
            grid = [[[F(chi[x,X,d,axis][block][n]) for d in D] for X in nodes] for x in nodes[:3]]
            by_D = (grid @ N.T) * (2 if label == "gG" else 1)
            for k in range(4):
                coeff = M @ by_D[:,:,k] @ L.T
                for (i,j), a in np.ndenumerate(coeff):
                    key = axis, f"{label} D{k} x{i} X{j}", n
                    if key in keys:
                        values[key] = a
                    else:
                        assert abs(a) <= 2e-11
assert set(values) == keys

for r in rows:
    actual = values[r["model"], r["observable"], int(r["power"])]
    diff = actual - F(r["source"])
    inside = abs(diff) <= F(r["tolerance"])
    r.update(actual=float(actual), residual=float(diff), status="match" if inside else "outside")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
