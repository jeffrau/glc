import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "9e0502a9aa594eb66bbe5bd870aa86bc84849a0828507d7779c8fd68d33f8807"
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

"""Eqs. (5.27a), (5.28) and (5.29), in powers of J′/J.
Harris uses J for the ground energy and 2J for a triplet or bandwidth.
"""
import json
from fractions import Fraction as F



def harmonics(nodes, values, n):
    """Change basis from powers of cos(q) to cos(jq) through j=3."""
    poly = monomials(nodes[:n+1], values[:n+1])
    for x, y in zip(nodes, values, strict=True):
        close(sum(c*x**k for k, c in enumerate(poly)), y, "dispersion interpolation")
    a, b, c, d = poly + [0]*(3-n)
    return tuple(map(float, (a+c/2, b+3*d/4, c/2, d/4)))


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


def extract(run, mode):
    bands = triplets(run["bands"], [[0], [0.5], [0.25], [1/6]], 3)
    hops = {}
    for i, j, (dx, dy, dz), series in run["hopping"]:
        require(i in range(3) and j in range(3) and dy == dz == 0, "Unexpected triplet basis")
        require((i, j, dx) not in hops and len(series) == 4, "Invalid hopping")
        hops[i, j, dx] = [z[0] for z in series]
        for x, y in series:
            close(y, 0, "Imaginary hopping")
            if i != j:
                close(x, 0, "Triplet mixing")
    values = {}
    ground = vector(run["ground"], 3, "Ground energy")
    for n, energies in enumerate(zip(*bands, strict=True)):
        values["harris", "ground", n] = 2 * ground[n]
        values["harris", "width", n] = energies[1] - energies[0]
        for j, coefficient in enumerate(harmonics([1, -1, 0, 0.5], energies, n)):
            for spin in range(3):
                t = hops.get((spin, spin, j), [0] * 4)[n] * (2 if j else 1)
                close(t, coefficient, f"Band vs hopping for harmonic {j} at {n}")
            values["harris", f"cos{j}", n] = t if mode == "compact" else coefficient
    return values


with open("result.json", encoding="utf-8") as stream:
    result = json.load(stream)

main, control = [extract(result[m], m) for m in ("compact", "full")]
for key, x in main.items():
    close(x, control[key], key)

references = read_csv("reference.csv")
values = printed_terms(main, references)
controls = printed_terms(control, references)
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
