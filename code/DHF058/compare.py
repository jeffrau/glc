import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "9549b100c177eb9439c3ffd705434a2fdda14f3b471a646733fb67153689c577"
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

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

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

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

def triplets(result, points):
    energies = []
    for b in branches(result, points):
        branch, = b['branches']
        require(branch['multiplicity'] == 3, 'Expected an isolated triplet')
        energies.append(vector(branch['energy'], b['known_order'], 'triplet'))
    return energies

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Eqs. (5), (7) and (8), in units of J′.
Recover powers of the second coupling and the cosine series of Eq. (5).
"""
import json
from fractions import Fraction as F



def triplets(bands, points, order):
    out = []
    for band, q in zip(bands, points, strict=True):
        branch, = band["branches"]
        require(band["q"][:len(q)] == q and band["known_order"] == order
                and branch["multiplicity"] == 3, f"Incomplete triplet at {q}")
        xs = vector(branch["energy"], order, f"Triplet at {q}")
        close(xs[0], 1, "Isolated triplet")
        out.append(xs)
    return out


def printed_terms(all_terms, references):
    """Check omitted powers too, while grading only the terms in print."""
    selected = {}
    for row in references:
        key = row["model"], row["observable"], int(row["power"])
        selected[key] = all_terms.pop(key)
    for key, value in all_terms.items():
        close(value, 0, f"Unprinted term {key}")
    return selected


with open("result.json", encoding="utf-8") as stream:
    samples = json.load(stream)

nodes = [0, 1, -1, 0.5, -0.5, 0.75]
holdout = -0.375
require([s["t"] for s in samples] == nodes + [holdout], "Missing coupling ratio")
bands = [triplets(s["bands"], [[0], [0.5], [0.25], [1/6]], 5) for s in samples]
terms = {}
for n in range(6):
    columns = []
    for q in range(4):
        y = [s[q][n] for s in bands]
        poly = monomials(nodes, y[:-1])
        test = sum(a * holdout**i for i, a in enumerate(poly))
        require(abs(test - y[-1]) < 2e-13 and all(abs(a) <= 2e-13 for a in poly[n+1:]),
                f"Interpolation failed at order {n}, momentum {q}")
        columns.append(poly)
    for j in range(n + 1):
        y = [p[j] for p in columns]
        coefficients = {"eq7_zero": y[0], "eq8_pi": y[1]}
        if n <= 3:
            # Convert powers of cos(k) to cos(mk), m = 0,…,3.
            a, b, c, d = monomials([1, -1, 0, F(1, 2)], y)
            for m, x in enumerate((a+c/2, b+3*d/4, c/2, d/4)):
                coefficients[f"eq5_cos{m}"] = x
        for label, x in coefficients.items():
            terms["quadrumer_chain", f"{label}_j2^{j}", n] = float(x)

references = read_csv("reference.csv")
values = printed_terms(terms, references)
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(F(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
