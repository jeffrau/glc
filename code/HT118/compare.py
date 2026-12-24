import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "421705db2afefe6359d0c535144645e1e85a84c80217e072195b9aa543be9c99",
    "sums.csv": "1d41b2e3d8fc9e6e8cda103a1d45a43e46e209e888fd04106fb5a99f138e9700"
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

"""Table 1. Recover every homogeneous exchange coefficient from the signed grid."""
import json

with open("result.json") as f:
    data = json.load(f)

grid = range(-5, 6)
positions = [f"{i},{j}" for i in range(3) for j in range(i,6-i)]
require(set(data) == {f"{y},{z}" for y in grid for z in grid}, "Exchange grid")
for sample in data.values():
    require(set(sample) == set(positions), "Spatial grid")
    for pos, a in sample.items():
        vector(a, 10, pos)
        distance = sum(map(int, pos.split(",")))
        require(not any(a[1::2]) and not any(a[:2*distance]), "Odd powers or range")
        require(all(v.is_integer() and abs(v) < 2**53 for v in a), "Grid precision")

values = {}
totals = {}
for pos in positions:
    label = "r" + pos.replace(",", "")
    for k in range(2, 11, 2):
        # At fixed Jx=1 the remaining powers determine its exponent by homogeneity.
        rows = [interpolate(grid, [data[f"{y},{z}"][pos][k] for z in grid]) for y in grid]
        for c in range(11):
            column = interpolate(grid, [r[c] for r in rows])
            for b, v in enumerate(column):
                if not v:
                    continue
                a = k-b-c
                require(a >= 0 and v.denominator == 1, "Polynomial degree or integrality")
                values[label, f"Jx{a} Jy{b} Jz{c}", k] = float(v)
        if k >= 2*sum(map(int, pos.split(","))):
            totals[label,k] = data["1,1"][pos][k]

# Each sum is a dependent check, so it receives no additional coefficient credit.
sums = read_csv("sums.csv")
require(len(sums) == len(totals) == 33, "Isotropic sums")
for row in sums:
    key = row["model"], int(row["power"])
    require(totals.pop(key) == int(row["sum"]), "Isotropic sum")

references = read_csv("reference.csv")
assert len(references)
comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))
write_csv("comparison.csv", comparisons)
