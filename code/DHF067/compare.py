import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "17dc8afd779798c220493982b951e2943a124c46f59ea6877e08d1b277d42c46"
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

"""Real-space bilayer triplet, curvature and susceptibility.
Tables I and II, p. 11310 and the definition of 2CD on p. 11311.
"""
import json
from math import fsum


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

hops = {(x, y): vector(row, 8, "Hopping") for x, y, row in data["hops"]}
require(len(hops) == len(data["hops"]) == 145, "Complete Manhattan ball")
(point,) = data["gap"]
(branch,) = point["branches"]
require(point["q"] == [0.5, 0.5] and branch["multiplicity"] == 3, "Triplet at Q")
gap = vector(branch["energy"], 8, "Gap")
susceptibility = vector(data["chi"], 8, "Susceptibility")
energy = vector(data["energy"], 8, "Rung")
values = {}
curvature = []

# Differentiate the Fourier sum twice along x at Q = (π, π).
for n in range(9):
    close(fsum((-1) ** (x + y) * hop[n] for (x, y), hop in hops.items()), gap[n], "Fourier sum")
    curvature.append(fsum(-x * x * (-1) ** (x + y) * hop[n] for (x, y), hop in hops.items()))
    values["II", "8E", n] = 4 * energy[n]
    values["II", "gap", n] = gap[n]
    values["II", "chi", n] = susceptibility[n]
    values["II", "2CD", n] = fsum(gap[k] * curvature[n - k] for k in range(n + 1))

# Table I lists four times the sum over the whole square orbit.
for i in range(9):
    for j in range(min(i, 8 - i) + 1):
        orbit = [hop for (x, y), hop in hops.items() if sorted((abs(x), abs(y))) == [j, i]]
        require(len(orbit) == (1 if i == 0 else 4 if i == j or j == 0 else 8), "Orbit")
        for n in range(9):
            for hop in orbit:
                close(hop[n], orbit[0][n], "Point group")
            if n < i + j or (i, j, n) in [(0, 0, 1), (1, 0, 2)]:
                close(orbit[0][n], 0, "Absent power")
            else:
                values["I", f"r{i}{j}", n] = 4 * fsum(hop[n] for hop in orbit)

references = read_csv("reference.csv")
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
