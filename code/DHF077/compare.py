import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f42712fa3a173ca585d6c97609594d3f45a3671eaabaedede10c7b470a2e08ec"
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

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

"""Eq. (1), lower and upper J₁ boundaries in powers of J₂ at J = 1.
Solve the two zero-curvature boundaries on independent ratio grids.
"""
import json
import math
from fractions import Fraction as F


RATIOS = ((2, 1, 3, 0, 4, -1, 5), (2, 1.5, 2.5, 1, 3, .5, 3.5))
STEPS = (1/16, 1/32, 1/64)


def multiply(p, q):
    return [sum(p[i]*q[n-i] for i in range(n+1)) for n in range(len(p))]


def implicit_boundary(curves, nodes, order):
    """Solve the zero of the band curvature, with J2=y and J1=y*r(y)."""
    # Divide curvature by y. Its constant term is linear in r.
    powers = [monomials(nodes[:n+1], [F(xs[n]) for xs in curves[:n+1]])
              for n in range(1, order+1)]
    slope = powers[0][1]
    r = [F(0)]*order
    for k in range(order):
        value = F(0)
        for n, poly in enumerate(powers[:k+1]):
            acc = [F(0)]*order
            for coeff in reversed(poly):
                acc = multiply(acc, r)
                acc[0] += coeff
            value += acc[k-n]
        r[k] = -value/slope
    return list(map(float,r))


def boundary_data(runs, mode):
    def curvatures(name):
        r = runs[name]
        points = [[0], [.5]]
        bands = branches(r, points, direction=[1])
        values = []
        for q, band in zip(points, bands, strict=True):
            branch, = band["branches"]
            xs = branch["curvature"]
            if (band["q"] != q or band["direction"] != [1] or branch["multiplicity"] != 3
                    or branch["derivative_status"] != "resolved" or band["known_order"] != r["computed_order"]
                    or len(xs) != r["computed_order"]+1 or not all(map(math.isfinite, xs))):
                raise ValueError("Expected resolved triplet curvature")
            values.append(xs)
        return values

    nodes = RATIOS[mode]
    data = [curvatures(f"edge{mode}_{i}") for i in range(len(nodes))]
    result = {}
    for label, grid in zip(("upper", "lower"), zip(*data, strict=True), strict=True):
        for n, x in enumerate(implicit_boundary(grid, nodes, 6), 1):
            result[label, n] = x
    if not mode:
        rows = []
        for i, y in enumerate(STEPS):
            values = [math.fsum(curvatures(f"sign{m}_{i}")[0])/(math.tau**2*y**5) for m in range(2)]
            if not (abs(values[1]) < y and abs(values[0]-.75) < 3*y):
                raise ValueError("Direct curvature diagnostic changed")
            rows.append(dict(J2=y, printed=values[0], sign_reversed=values[1]))
        write_csv("coupled_boundary.csv", rows)
    return result


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {'edge0_0': 6, 'edge0_1': 6, 'edge0_2': 6, 'edge0_3': 6, 'edge0_4': 6, 'edge0_5': 6, 'edge0_6': 6, 'edge1_0': 6, 'edge1_1': 6, 'edge1_2': 6, 'edge1_3': 6, 'edge1_4': 6, 'edge1_5': 6, 'edge1_6': 6, 'sign0_0': 7, 'sign0_1': 7, 'sign0_2': 7, 'sign1_0': 7, 'sign1_1': 7, 'sign1_2': 7}
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
main, alternate = [boundary_data(data, mode) for mode in (0, 1)]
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
