import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bd35852d533902d46620e6923eb5ce8b0032c442800d06aa81b862c28837dfbf"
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

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Supplementary Eq. (S8), S = 1 bound mode.
Extract the triplet pole at two relative-coordinate cutoffs.
"""
import json
import math
from fractions import Fraction

import glc



def harmonics(nodes, values, n):
    """Change basis from powers of cos(q) to cos(jq) through j=3."""
    poly = monomials(nodes[:n+1], values[:n+1])
    for x, y in zip(nodes, values, strict=True):
        close(sum(c*x**k for k, c in enumerate(poly)), y, "dispersion interpolation")
    a, b, c, d = poly + [0]*(3-n)
    return tuple(map(float, (a+c/2, b+3*d/4, c/2, d/4)))


def bound_data(runs, mode):
    # The antisymmetric triplet remains isolated on this interval.
    nodes = [-1., -.9375, -.8125, -.75, -.875]
    points = [[math.acos(x)/math.tau] for x in nodes]
    cutoff = (88, 100)[mode]
    solutions = glc.Result(runs["ladder"]).pair_bound_series(
        points, cutoff=cutoff, mesh=64, flavor_exchange="antisymmetric")
    energies = []
    for q, item in zip(points, solutions, strict=True):
        shell, = item["shells"]
        pole, = [p for p in shell["poles"] if p["multiplicity"] == 3]
        if (item["status"] != "resolved" or item["q"] != q or item["flavor_exchange"] != -1
                or item["cutoff"] != cutoff or item["order"] != 3 or pole["status"] != "bound"
                or not 0 <= pole["leakage"] < 1e-9 or not 0 <= pole["cutoff_error"] < 1e-12
                or len(pole["energy"]) != 4):
            raise ValueError("Missing isolated triplet")
        energies.append(pole["energy"])
    return {(f"cos{j}", n): x for n, values in enumerate(zip(*energies, strict=True))
            for j, x in enumerate(harmonics(nodes, values, n))}


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require(data["ladder"]["computed_order"] == 3, "Third order required")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
main, alternate = [bound_data(data, mode) for mode in (0, 1)]
controls = {}
# Supplement Eqs. (S5) and (S9). The edge is twice the one-magnon
# energy at pi-q/2. Both momenta lie on the same symmetric pair branch.
hopping = glc.Result(data["ladder"]).hopping
for key in keys:
    model, obs, n = key
    if model == "ladder_bound":
        values[key] = main[obs, n]
    else:
        h = int(obs[-1])
        amplitudes = [sum(c[n].real for (a,b,d),c in hopping.items()
                          if a == b == spin and abs(d[0]) == h) for spin in range(3)]
        for x in amplitudes:
            close(x, amplitudes[0], "spin degeneracy")
        factor = 2*(-1)**h if model == "continuum" else 1
        values[key] = factor * amplitudes[0]
for idx, x in main.items():
    close(x, alternate[idx], idx)
require(len(values) == len(references) == 26, "coefficient coverage")

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
