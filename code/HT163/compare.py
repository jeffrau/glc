import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "cf9333becda60cd28f2ba1c65a2eef9f3b557eb0189d35b9856e18dd3f30eb08"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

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

"""Spin-one XXZ chain in a field with single-ion anisotropy.
Eqs. (1) and (2), pp. 1–2.
"""
import json
from fractions import Fraction
from math import fsum, log


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(len(data) == 114, "Grid and two controls")
grid = {}
for j, h, z, d, line in data:
    close(vector(line, 6, "log Z")[0], log(3), "Entropy")
    if d == 1:
        grid[j*j, h*h, z] = line
xs = [0, .25, 1, 2.25]
zs = [-1.5, -1, -.5, 0, .5, 1, 1.5]
require(len(grid) == 112, "Grid")
keys = {(r["model"], r["observable"], int(r["power"])) for r in references}
values, controls = {}, []
for n in range(1, 7):
    col = {(x, y): interpolate(zs, [-grid[x, y, z][n] for z in zs]) for x in xs for y in xs}
    for k in range(n+1):
        row = {x: interpolate(xs, [col[x, y][k] for y in xs]) for x in xs}
        for b in range((n-k)//2+1):
            for a, c in enumerate(interpolate(xs, [row[x][b] for x in xs])):
                d = n-2*a-2*b-k
                key = "W", f"{2*a}{2*b}{k}{d}", n-1
                if key in keys:
                    values[key] = float(c)
                else:
                    close(c, 0, "Omitted power")
    for j, h, z, d, line in data[-2:]:
        pred = fsum(v*j**u*h**w*z**k*d**i for (_, term, p), v in values.items() if p == n-1
                    for u, w, k, i in [map(int, term)])
        close(pred, -line[n], "Withheld point")
        controls.append(dict(J=j, h=h, delta=z, D=d, power=n-1, actual=-line[n], fit=pred))
write_csv("control.csv", controls)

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
