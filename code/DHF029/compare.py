import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['integer', 'source'])
inventory = {
    "reference.csv": "047bc11788af4850608bb808d65a8fc1210239c8391a473e2000e7d3a9f037aa",
    "tables.csv": "c8901b8c079032d0d3796b0f967597d304886534fdb8f58628c285e554c1ae01"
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

import math, csv, json
from fractions import Fraction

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

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def thermal_polynomials(data, order, per_cell):
    """Recover all exchange powers at each beta order on the integer grid."""
    require(set(data) == {str(x) for x in range(order + 1)}, 'Incomplete exchange grid')
    grid = [data[str(x)] for x in range(order + 1)]
    require(all((r['computed_order'] == order and r['arithmetic'] == 'rational' for r in grid)), 'Unexpected thermal order or arithmetic')
    result = {}
    for obs in ('log_partition', 'susceptibility'):
        cols = [coefficients(r, obs) for r in grid]
        for m in range(len(cols[0])):
            ys = [Fraction(col[m]) * per_cell for col in cols]
            poly = monomials(range(order + 1), ys)
            degree = m - (obs == 'susceptibility')
            require(not any(poly[degree + 1:]), f'Unexpected degree at {obs} power {m}')
            for n, value in enumerate(poly):
                result[obs, n, m] = value
    return result

def dimer_table(tables, data, order, scale, sites, chi_shift):
    """Resolve tabulated beta^k Z0^(-l) terms from exact per-spin thermal coefficients."""
    from math import factorial
    rows = tables
    grid = thermal_polynomials(data, order, sites)
    z = [Fraction(4)] + [Fraction(3 * (-1) ** k, factorial(k)) for k in range(1, order + 1)]
    inverse = [[Fraction(1)] + [Fraction(0)] * order]
    for _ in range(max((int(r['l']) for r in rows))):
        ys = []
        for m, c in enumerate(inverse[-1]):
            ys.append((c - sum((z[j] * ys[m - j] for j in range(1, m + 1)))) / z[0])
        inverse.append(ys)
    groups = {}
    for r in rows:
        group = (r['observable'], int(r['n']))
        key = (int(r['k']), int(r['l']))
        cells = groups.setdefault(group, {})
        require(key not in cells, f'Duplicate table entry {group} {key}')
        cells[key] = int(r['integer'])
    checks, projected, resolved = ({}, [], [])
    for (obs, n), cells in sorted(groups.items()):
        shift = chi_shift if obs == 'susceptibility' else 0
        stop = order - (obs == 'susceptibility') - shift
        pivots = {}
        powers = []
        for m in range(stop + 1):
            row = [inverse[l][m - k] if k <= m else Fraction(0) for k, l in cells]
            factor = scale(obs, n)
            actual = grid[obs, n, m + shift]
            ref = factor * sum((a * c for a, c in zip(row, cells.values())))
            row.append(actual / factor)
            for j, base in pivots.items():
                if row[j]:
                    row = [a - row[j] * b for a, b in zip(row, base)]
            pivot = next((j for j, x in enumerate(row[:-1]) if x), None)
            if pivot is not None:
                row = [a / row[pivot] for a in row]
                for j, base in pivots.items():
                    if base[pivot]:
                        pivots[j] = [a - base[pivot] * b for a, b in zip(base, row)]
                pivots[pivot] = row
            powers.append(dict(observable=obs, n=n, beta=m, actual=actual, reference=ref, residual=actual - ref, independent=pivot is not None))
        full = len(pivots) == len(cells)
        for j, ((k, l), c) in enumerate(cells.items()):
            unique = j in pivots and sum((bool(a) for a in pivots[j][:-1])) == 1
            value = pivots[j][-1] if unique else ''
            resolved.append(dict(observable=obs, n=n, k=k, l=l, printed=c, recovered=value, rank=len(pivots), columns=len(cells), graded=full))
            if full:
                checks[f'{obs}_k{k}_l{l}', n] = (value, Fraction(c))
        for r in powers:
            m = r['beta']
            r['graded'] = not full and r['independent'] and (m >= n + (obs == 'susceptibility') - shift)
            if r['graded']:
                checks[f'{obs}_beta{m}', n] = (r['actual'], r['reference'])
            projected.append(r)
    for r in projected:
        require(r['residual'] == 0, f'Exact thermal disagreement {r}')
    for r in resolved:
        require(r['recovered'] in ('', r['printed']), f'Exact source disagreement {r}')
    return (checks, resolved, projected)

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

"""Recover the printed dimer coefficients that the thermal series determines uniquely."""
import json
from fractions import Fraction
from math import factorial



def scale(obs, n):
    # Tables 1 and 2 expand in the negative of the plane coupling.
    return Fraction((-1)**n, 12**n * factorial(n) * (12 if obs == "susceptibility" else 1))


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

# Per dimer, using chi directly.
tables = read_csv("tables.csv")
checks, resolved, projected = dimer_table(tables, data, order=11, scale=scale, sites=2, chi_shift=0)
write_csv("entries.csv", resolved)
write_csv("projections.csv", projected)

results = {("square_bilayer", obs, n): pair for (obs, n), pair in checks.items()}

for row in references:
    key = row["model"], row["observable"], int(row["power"])
    require(results[key][1] == Fraction(row["source"]), f"Source conversion changed at {key}")
values = {key: actual for key, (actual, _) in results.items()}

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = Fraction(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
