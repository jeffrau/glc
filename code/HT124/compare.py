import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6d903faab89da29a7c45c1c0754079fba8baa7e39a782bdf81f4e648fc2e82e3"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

"""Recover the three-variable polynomials using exact differences on a triangular grid."""
import csv
import json
from fractions import Fraction


def coefficients(values):
    # Interpolate at 0, 1, ... by Newton differences.
    terms = list(values)
    for k in range(1, len(terms)):
        for i in range(len(terms) - 1, k - 1, -1):
            terms[i] = (terms[i] - terms[i - 1]) / k
    result = [terms[-1]]
    for k in range(len(terms) - 2, -1, -1):
        result = [u - k*v for u, v in zip([terms[k]] + result, result + [0])]
    return result


with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

polys = {}
for family, samples in data.items():
    degree = 11 if family == "log_partition" else 5
    for n in range(1, 12 if degree == 11 else 7):
        # Chapter II gives powers of β/4 and Chapter I gives powers of β.
        scale = 1 if family == "transverse" else 4**n
        d = n - int(family != "log_partition")
        # At fixed x, recover the y polynomial after subtracting terms already
        # determined by lower x nodes using bivariate Newton interpolation.
        grid = {tuple(map(int, xy.split(","))): scale * Fraction(v[n]) for xy, v in samples.items()}
        poly = {}
        for j in reversed(range(d + 1)):
            column = []
            for x in range(d + 1 - j):
                values = [grid[x, y] for y in range(j + 1)]
                column.append(coefficients(values)[j])
            for i, c in enumerate(coefficients(column)):
                poly[i, j, d - i - j] = c
            for x, y in grid:
                grid[x, y] -= y**j * sum(poly[i, j, d-i-j]*x**i for i in range(d+1-j))
        assert not any(grid.values())
        polys[family, n] = poly

for row in rows:
    _, i, j, k = row["model"].split("_")
    actual = polys[row["observable"], int(row["power"])][int(i), int(j), int(k)]
    residual = actual - Fraction(row["source"])
    row.update(actual=str(actual), residual=str(residual), status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
