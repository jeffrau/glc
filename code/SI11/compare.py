import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f2d2493b496ef64c5f91b41ecddba53d3ac6fd129476c5c6598b9bc1a0a44638"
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


def require(condition, message):
    if not condition:
        raise ValueError(message)

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Uniform large-D susceptibility and ratio estimates.
Tables I–II and Eqs. (5)–(6), p. 1068.
"""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for name, row in data.items():
    coefficients = [v / 2 for v in vector(row, 5, name)]
    for n, v in enumerate(coefficients):
        values[name, "A", n] = v
    ratios = [0] + [y / x for x, y in zip(coefficients, coefficients[1:])]
    for n in (3, 4, 5):
        values[name, "critical", n] = (n * ratios[n] - (n - 2) * ratios[n - 2]) / 2
        values[name, "gamma", n] = 1 + (ratios[n - 2] - ratios[n]) / (
            ratios[n] / (n - 2) - ratios[n - 2] / n
        )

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
