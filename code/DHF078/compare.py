import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "aef1988e308adde1d6cd6846ab30c0b3200141c1b9a1ea9f226197f1ae73b9a2"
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def hoppings(result, deltas):
    """Read the triplet hopping at each labeled displacement, checking all three copies."""
    order = result['computed_order']
    if result['excitation_flavors'] != [dict(index=i, site_index=0, local_level=i + 1) for i in range(3)]:
        raise ValueError('Changed triplet basis')
    by_delta = {}
    for hop in result['hopping']:
        a, b = (hop['a'], hop['b'])
        dx, dy, dz = hop['delta']
        xs = hop['coefficients']
        if dz or len(xs) != order + 1 or (not (0 <= a < 3 and 0 <= b < 3)) or any((not math.isfinite(x) or not math.isfinite(y) or abs(y) > 2e-13 for x, y in xs)):
            raise ValueError('Invalid hopping')
        if a != b:
            if any((abs(x) > 2e-13 for x, _ in xs)):
                raise ValueError('Unexpected triplet mixing')
            continue
        if (dx, dy, a) in by_delta:
            raise ValueError('Duplicate hopping')
        by_delta[dx, dy, a] = [x for x, _ in xs]
    zero = [0.0] * (order + 1)
    out = {}
    for label, (dx, dy) in deltas.items():
        xs = by_delta.get((dx, dy, 0), zero)
        for i in range(3):
            other = by_delta.get((dx, dy, i), zero)
            if any((abs(x - y) > 2e-13 for x, y in zip(xs, other, strict=True))):
                raise ValueError(f'Triplet copies differ for {label}')
        out[label] = xs
    return out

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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Eq. (2), with X = J₁.
Compare zigzag harmonics from real-space hops and band energies.
"""
import json


AXES = ((-1, -.5, .5, 1), (-.75, -.25, .25, .75))


def harmonics(nodes, values, n):
    """Change basis from powers of cos(q) to cos(jq) through j=3."""
    poly = monomials(nodes[:n+1], values[:n+1])
    for x, y in zip(nodes, values, strict=True):
        close(sum(c*x**k for k, c in enumerate(poly)), y, "dispersion interpolation")
    a, b, c, d = poly + [0]*(3-n)
    return tuple(map(float, (a+c/2, b+3*d/4, c/2, d/4)))


def chain_data(runs, mode):
    def dispersion(name):
        r = runs[name]
        raw = hoppings(r, {f"cos{i}": (i, 0) for i in range(4)})
        cells = [[0], [.5], [.25], [1/6]]
        bands = triplets(r, cells)
        result = {}
        for n, values in enumerate(zip(*bands, strict=True)):
            for j, v in enumerate(harmonics([1, -1, 0, .5], values, n)):
                t = raw[f"cos{j}"][n]*(2 if j else 1)
                close(t, v, "band versus hopping")
                result[f"cos{j}", n] = t if mode == 0 else v
        return result, bands

    zigzag = {}
    nodes = AXES[mode]
    grid = [dispersion(f"zig{mode}_{i}")[0] for i in range(4)]
    for label, n in grid[0]:
        for p, c in enumerate(monomials(nodes, [d[label, n] for d in grid])):
            if p > n:
                close(c, 0, "zigzag degree")
                continue
            i, j = (p, n-p) if mode == 0 else (n-p, p)
            zigzag[f"{label}_X{i}_Y{j}", n] = float(c)
    return zigzag


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {'zig0_0': 3, 'zig0_1': 3, 'zig0_2': 3, 'zig0_3': 3, 'zig1_0': 3, 'zig1_1': 3, 'zig1_2': 3, 'zig1_3': 3}
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
main, alternate = [chain_data(data, mode) for mode in (0, 1)]
controls = {}
for key in keys:
    model, obs, n = key
    values[key] = main[obs, n]
    controls[key] = alternate[obs, n]
for idx, x in main.items():
    close(x, alternate[idx], idx)

assert len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
