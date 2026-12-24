import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c975eb394e6e54acc5e1c75926d013af9e55c835e7c692d35d59a2223ab953ac"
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

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Mixed susceptibility and reciprocal coefficients.
Table I, Eqs. (18)–(23) and Figs. 2 and 3, pp. A1317–A1319.
"""
import json
from collections import defaultdict
from fractions import Fraction



def exchange_polynomial(grid, degree):
    # Fit the homogeneous series in J2/J1. J1 = 0 fixes the highest power.
    if degree == 0:
        coefficients = [grid[1, 0]]
    else:
        top = grid[0, 1]
        finite = sorted(
            (Fraction(j2, j1), (value - top * j2**degree) / j1**degree)
            for (j1, j2), value in grid.items()
            if j1
        )
        nodes, samples = zip(*finite[:degree])
        coefficients = interpolate(nodes, samples) + [top]

    for (j1, j2), value in grid.items():
        total = sum(x * j1 ** (degree - m) * j2**m for m, x in enumerate(coefficients))
        require(total == value, "Rational grid consistency")
    return coefficients


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

grids = defaultdict(dict)
for label, result in data.items():
    name, j1, j2 = label.split(",")
    susceptibility = result["series"]["susceptibility_per_site"]["coefficients"]
    a = [4 * Fraction(v) for v in susceptibility[1:]]
    require(len(a) == 5 and a[0] == 1, "Curie limit")
    b = [Fraction(1)]
    for n in range(1, 5):
        b.append(-sum(a[i] * b[n - i] for i in range(1, n + 1)))
    for key, row in [("a", a), ("b", b)]:
        for n in range(2, 5):
            grids[name, key, n][int(j1), int(j2)] = row[n]
values = {}
for (name, observable, n), grid in grids.items():
    for m, v in enumerate(exchange_polynomial(grid, n)[1:-1], 1):
        values[f"{name}/{m}", observable, n] = (v)

references = read_csv("reference.csv")

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = (Fraction(row["source"]))
    residual = actual - source
    tolerance = Fraction(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
