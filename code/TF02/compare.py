import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "63b9e9cb10b1b003173c5ac5b4b5e29405a905141b3d4b621e11139b5e224b73"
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

def require(condition, message):
    if not condition:
        raise ValueError(message)

def band_coefficients(result, momentum=(0, 0, 0)):
    """Require the production band series at the paper's reduced momentum."""
    matches = [b for b in result['bands'] if tuple(b['q']) == tuple(momentum)]
    if len(matches) != 1 or 'series' not in matches[0]:
        raise ValueError(f'Missing unique production band series at {momentum}')
    series = matches[0]['series']
    order = result['computed_order']
    values = series['coefficients']
    if result.get('arithmetic') == 'rational':
        values = [float(Fraction(v)) for v in values]
    if series['known_order'] != order or len(values) != order + 1 or (not all(map(math.isfinite, values))):
        raise ValueError('Invalid production band coefficients')
    return values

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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Table 1. High-field energy, gap and susceptibility, with shorter overlap runs."""

import json


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
for key in keys:
    model, obs, n = key
    if obs == "energy":
        x = coefficients(data["field_" + model], "energy")[n]
        if n <= data[model]["computed_order"]:
            close(x, coefficients(data[model], "energy")[n], key)
        x += int(n == 0)
    elif obs == "gap":
        name = "field_pauli_tri" if model == "pauli_tri" else model
        x = band_coefficients(data[name])[n]
        if n <= data[model]["computed_order"]:
            close(x, band_coefficients(data[model])[n], key)
    else:
        x = coefficients(data[model + "_chi"], "susceptibility")[n]
        if n <= 2:
            # Each field insertion adds one power, so three samples suffice here.
            e = [coefficients(data[f"{model}_h{j}"], "energy")[n + 2] for j in range(3)]
            close(x, -2 * monomials([0, 1, 4], e)[1], key)
    values[key] = x

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
