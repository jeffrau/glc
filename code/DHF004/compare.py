import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "ab0e815d9350f59593f392b7b345698136529ed70794a687a1662b585d32e03d"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def grid_value(data, model, obs, n):
    nodes = (0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 0.75, -0.75)
    if model == 'grid_tri':
        nodes = (*nodes[:9], 2, -2, 4)
    m = int(obs.split('^')[1])
    chi = obs.startswith('Tchi')
    key = 'susceptibility' if chi else 'heat_capacity_over_kB'
    if model in ('grid_af1', 'grid_af2') and n > 6:
        require(m in (0, n), 'Only endpoint monomials available')
        return coefficients(data[model + ('_j1' if not m else '_j2')], key)[n + 1]
    samples = [coefficients(data[f'{model}_{i}'], key)[n + int(chi)] for i in range(n + 1)]
    return monomials(nodes, samples)[m]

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

"""Tables II–IV, J₂/J₁ = 0.5, 1, 1.5 and 2.5.
Compare the ordered bilayer harmonics, dimer bands, transverse response and thermal grid.
"""
import json
import math
from collections import defaultdict


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

with open("source.json", encoding="utf-8") as stream:
    metadata = json.load(stream)
orders = metadata["orders"]
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
for i in range(4):
    name = f"bilayer_{i}"
    r = data[name]
    # Map magnetic cell offsets to the original axes before grouping rotations.
    gap = []
    curvature = []
    for n in range(r["computed_order"] + 1):
        harmonics = defaultdict(list)
        for h in r["hopping"]:
            if h["a"] != 0:
                continue
            u, v, _ = h["delta"]
            a = h["b"]
            x, y = sorted((abs(u + v + a % 2), abs(u - v)), reverse=True)
            real, im = h["coefficients"][n]
            if not math.isfinite(im) or abs(im) > 1e-12:
                raise ValueError("Non-real bilayer hopping")
            harmonics[x, y, a // 2].append(real)
        terms = {k: math.fsum(v) for k, v in harmonics.items()}
        gap.append(math.fsum(terms.values()))
        # D is the coefficient of k_x^2 at zero in-plane momentum.
        curvature.append(-math.fsum((x * x + y * y) * c for (x, y, _), c in terms.items()) / 4)
        if i == 1:
            for (x, y, z), c in terms.items():
                key = (name, f"t({x},{y},{z})", n)
                if key in keys:
                    values[key] = c
    for key in keys:
        model, obs, n = key
        if model != name or key in values:
            continue
        if obs == "chi_perp":
            x = coefficients(data[name+"_chi_perp_sites"], "susceptibility")[n]
        elif obs == "gap":
            x = gap[n]
        elif obs == "velocity squared":
            x = 2*math.fsum(gap[j]*curvature[n-j] for j in range(n+1))
        elif obs.startswith("t("):
            x = 0  # No hopping at this displacement.
        else:
            x = coefficients(r, obs)[n]
        values[key] = x

r = data["dimer_bilayer_1"]
point, = branches(r, [[.5, .5]], direction=[1, 0])
band, = point["branches"]
require(band["multiplicity"] == 3 and band["derivative_status"] == "resolved", "Triplet minimum")
for key in keys:
    model, obs, n = key
    if model == "grid_layer":
        values[key] = grid_value(data, model, obs, n)
    elif model == "dimer_bilayer_1":
        if obs == "gap":
            x = band["energy"][n]
        elif obs == "velocity2":
            # d²(E²)/dk² = 2c² at the minimum, k = 2πq.
            x = math.fsum(band["energy"][i]*band["curvature"][n-i] for i in range(n+1))/math.tau**2
        else:
            x = coefficients(r, "susceptibility" if obs == "chi" else obs)[n]
        values[key] = x

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
