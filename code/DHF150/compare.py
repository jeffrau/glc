import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "29d67db4836c6717c27c6ef5c11344512b884405dd67c001d374eed53f92d030"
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

"""Rung, leg and DM anisotropy in BPCB.
Eqs. (1)–(9), (12), pp. 3–4, 6.
"""
import json
from fractions import Fraction
from math import cos, fsum, pi


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

series, values, checks = {}, {}, []
leg_terms = {
    "Eq8": {(1, 1): "A", (2, 0): "A A2 B2", (2, 1): "B2", (2, 2): "A A2", (3, 0): "A",
            (3, 1): "A A2 A3 B2 AB2", (3, 2): "A B2 AB2", (3, 3): "A A2 A3"},
    "Eq9": {(2, 0): "A A2 B2", (3, 0): "A", (3, 1): "A A2 B2", (3, 2): "A B2 AB2"},
}
for a, b, c, rows in data:
    require([r["q"] for r in rows] == [[i/8] for i in range(5)], "Grid")
    bands = [[vector(t["energy"], 3, "Band") for t in row["branches"]] for row in rows]
    for lo, mid, hi in bands:
        for line, v in zip([lo, mid, hi], [.875, 1, 1.125]):
            close(line[0], v, "Zeeman labeling")
        for u, v in zip(lo[1:], hi[1:]):
            close(u, v, "Doublet")
    for j in [0, 1]:
        for n in range(4):
            pts = [r[j][n] if n else 1 for r in bands]
            pts += pts[-2:0:-1]
            for d in range(5):
                v = fsum(x*cos(pi*d*i/4) for i, x in enumerate(pts))/(8 if d in (0, 4) else 4)
                if d > n:
                    close(v, 0, "Range")
                else:
                    series[a, b, c, j, n, d] = v
for n in range(4):
    for d in range(n+1):
        base = series[0, 0, 0, 0, n, d]
        close(base, series[0, 0, 0, 1, n, d], "Isotropy")
        if (n, d) in ((1, 0), (2, 1)):
            close(base, 0, "Isotropic zero")
        else:
            values["Eq2", f"cos{d}", n] = base
        if (n, d) == (3, 3):
            values["Eq9", "constant_cos3", 3] = base
        for j, rung, leg in [(1, "Eq4", "Eq8"), (0, "Eq5", "Eq9")]:
            def delta(a=0, b=0, c=0):
                return series[a, b, c, j, n, d]-base

            r = delta(c=1)
            close(delta(c=-1), -r, "Linear C")
            close(delta(c=2), 2*r, "Linear C")
            if (j, n, d) in ((1, 3, 0), (0, 1, 0), (0, 3, 0), (0, 3, 2)):
                values[rung, f"C_cos{d}", n] = r
            else:
                close(r, 0, "Rung zero")
            v, w = delta(1), delta(-1)
            q = (v+w)/2
            u = (delta(2)-v+w-4*q)/6
            p = (v-w)/2-u
            t = delta(0, 1)
            s = delta(1, 1)-v-t
            for a, b in [(-1, 1), (2, 1), (.25, -.5), tuple(data[-1][:2])]:
                close(delta(a, b), a*(p+a*(q+a*u))+b*b*(t+a*s), "Leg polynomial")
            for label, value in zip(["A", "A2", "A3", "B2", "AB2"], [p, q, u, t, s]):
                if label in leg_terms[leg].get((n, d), "").split():
                    values[leg, f"{label}_cos{d}", n] = value
                else:
                    close(value, 0, "Absent monomial")
j, d, r = 3.55, 1.44, 12.77
x = (j-d*d/(4*j))/r
for row in data[-1][-1][::4]:
    lo, mid, hi = [t["energy"] for t in row["branches"]]
    diff = fsum((mid[n]-lo[n])*x**n for n in range(1, 4))
    factor = r*86.17333262
    shift = x**3*(1/8-1/64)*cos(6*pi*row["q"][0])
    checks.append(dict(q=row["q"][0], GLC_u_eV=abs(diff)*factor, printed_u_eV=abs(diff+shift)*factor))
write_csv("splitting.csv", checks)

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
