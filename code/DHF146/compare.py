import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c789f7ba1acf0e2c3aa214c08ecb4d9f1d15fc84e9314a594f85d684858c31de"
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


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Coupled volborthite trimers.
Fig. 2a, Supplemental Material Figs. S2–S3, Eqs. (6)–(16), (23)–(28) and Table S4, pp. 9–11, 14.
"""
import json
from fractions import Fraction
from math import acos, cos, pi



def minimum(row):
    # Eqs. (13)–(16) on the published line k_u=k_v=Q/2.
    a, b, _, d, e, f, g = row
    def gap(q):
        return 2*a*(cos(q)-1)+(b+d+e)*(cos(2*q)-1)+2*f*(cos(3*q)-1)+g*(cos(4*q)-1)

    i = min(range(501), key=lambda i: gap(i*pi/1000))
    lo, hi = (i-1)*pi/1000, (i+1)*pi/1000
    for _ in range(54):
        l, r = (2*lo+hi)/3, (lo+2*hi)/3
        if gap(l) < gap(r):
            hi = r
        else:
            lo = l
    return -gap(lo), lo/pi


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values, low, high = {}, [], []
names = ["J1", "J2", "J2p", "J3", "J3p", "J4", "J5"]
axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (-.5, -.2, .2)]
require(len(data) == 3*len(axes), "Directions")
for k, axis in enumerate(axes):
    upper = []
    for (j1, jp, j2, h, rows), field in zip(data[3*k:3*k+3], [.4, 1.1, 1.9]):
        require((j1, jp, j2) == axis and h == field, "Couplings")
        hop = {}
        for i, j, (x, y, z), c in rows:
            for re, im in c:
                close(im, 0, "Real hopping")
            hop[i, j, x, y] = vector([u for u, v in c], 2 if h < 1 else 1, "Hop")
        def t(i, j, x, y, n=1):
            return hop.get((i, j, x, y), [0]*3)[n]

        close(t(0, 0, 0, 0, 0), .4, "Bare gap")
        if h < 1:
            orders = []
            for n in [1, 2]:
                row = [2*t(0, j, x, y, n) for j, x, y in
                       [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, -1), (0, 1, 1), (1, 1, 0), (0, 2, 0)]]
                a, b, c, d, e, f, g = row
                close(2*t(1, 1, 1, 1, n), d, "Other sublattice J3")
                close(2*t(1, 1, 1, -1, n), e, "Other sublattice J3p")
                close(2*t(0, 1, 1, 1, n), f, "Reflected J4")
                close(t(0, 0, 0, 0, n), -(2*a+b+c+d+e+2*f+g), "Uniform spin rotation")
                orders.append(row)
            low.append(orders)
        else:
            upper.append([2*t(0, 1, 0, 0), 2*t(0, 0, 1, 0), t(0, 0, 0, 0)])
    (x, y, u), (v, w, s) = upper
    close(x, v, "Reverse flip 1")
    close(y, w, "Reverse flip 2")
    high.append([x, y, -(s+u)/2, (u-s)/2])  # xy terms, 2z1+z2, h0 shift

for i, suffix in enumerate("1p2"):
    m = 0 if i < 2 else 1
    values["Eq6", names[m]+"_"+suffix, 1] = low[i][0][m]
    x, y, z, h0 = high[i]
    values["Eq24", "xy"+str(m+1)+"_"+suffix, 1] = [x, y][m]
    values["Eq24", "z"+str(m+1)+"_"+suffix, 1] = z/(2-m)
    values["Eq24", "h0_"+suffix, 1] = h0
# Nonzero monomials in each printed quadratic polynomial.
for k, (i, j, label, terms) in enumerate([(0, 0, "11", [0, 1, 2, 3, 4]), (1, 1, "pp", [0, 1, 2, 3, 4]),
        (2, 2, "22", [1, 6]), (0, 1, "1p", [0, 1, 2, 3, 4]), (0, 2, "12", [0, 5]), (1, 2, "p2", [0, 5])]):
    for m, key in enumerate(names):
        v = low[k][1][m]
        if i != j:
            v -= low[i][1][m]+low[j][1][m]
        if m in terms:
            values["Eq8", key+"_"+label, 2] = v
        else:
            close(v, 0, "Absent monomial")

first, delta = low[-1]
first = [252*x for x in first]
second = [v+252*x for v, x in zip(first, delta)]
rounded = [round(v, 1) for v in second]
conversion = 2.151*.671713815  # g μ_B / k_B, K/T
checks = []
for label, n, row in [("first", 1, first), ("second", 2, second), ("rounded", 2, rounded),
                      ("I", 2, second[:3]+[0]*4), ("II", 2, second[:4]+[0]*3),
                      ("rounded I", 2, rounded[:3]+[0]*4), ("rounded II", 2, rounded[:4]+[0]*3)]:
    h, q = minimum(row)
    checks.append(dict(model=label, hc1_K=h, Hc1_T=h/conversion, Q_over_2pi=q))
    if label.startswith("rounded"):
        continue
    if label in ("first", "second"):
        for key, value in zip(names[:2 if n == 1 else 7], row):
            values[label, key, n] = value
    values[label, "hc1_K", n], values[label, "Hc1_T", n], values[label, "Q", n] = h, h/conversion, q
write_csv("minima.csv", checks)
x, y, z, h0 = [252*v for v in high[-1]]
z2 = 252*.2*high[2][2]
for name, v in zip(["xy1", "z1", "xy2", "z2"], [x, (z-z2)/2, y, z2]):
    values["Eq25", name, 1] = v
center = 378+h0
width = z+y+x*x/(2*y)
left, right = center-width, center+width
for key, v in zip(["h0", "hc2", "hc3", "Hc2", "Hc3", "Q", "width_T"],
                  [center, left, right, left/conversion, right/conversion, acos(-x/(2*y))/pi, 2*width/conversion]):
    values["high", key, 1] = v

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
