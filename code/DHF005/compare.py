import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "f24e788b43a24723b32707d08afb65fbeb1762e61e95839f30775acf74378666"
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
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

"""Table I and Eqs. (A1)–(A3), in powers of J₁/J₂.
Interpolate in R = S(S+1) and test every unused physical spin.
"""
import json
import math
from fractions import Fraction as F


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
samples = {}
for name, r in data.items():
    gap, = triplets(r, [[.5, .5]])
    samples[name] = dict(energy=coefficients(r, "energy"), gap=gap,
                         chi=coefficients(r, "susceptibility"))
nodes = [F(t*(t+2), 4) for t in range(1, 9)]
fits = {}
roundoff = {}
for key in keys:
    model, obs, n = key
    if model != "bilayer_polynomial":
        name = "bil9_"+model if model == "dimer_bilayer_2" else model
        values[key] = samples[name][obs][n]
        if n < len(samples[model][obs]):
            close(values[key], samples[model][obs][n], key)
        continue
    label, power = obs.split(" R^")
    first = (2 if n else 1) if label == "energy" else int(n > 0)
    count = max(1, n+1-first)
    if (label, n) not in fits:
        # Remove the known leading power and susceptibility prefactor.
        ys = [F(samples[f"dimer_bilayer_{i}"][label][n])/r**first/(4*r/3 if label == "chi" else 1)
              for i, r in enumerate(nodes, 1)]
        fit = interpolate(nodes[:count], ys[:count])
        for r, y in zip(nodes[count:], ys[count:], strict=True):
            close(sum(a*r**j for j, a in enumerate(fit)), y, (label, n, r))
        # Propagate half a floating-point spacing at each input through the same
        # linear interpolation to estimate floating-point sensitivity.
        radii = [math.ulp(samples[f"dimer_bilayer_{i}"][label][n])/2/r**first
                 /(4*r/3 if label == "chi" else 1) for i, r in enumerate(nodes[:count], 1)]
        basis_polys = [interpolate(nodes[:count], [int(i == j) for j in range(count)])
                       for i in range(count)]
        fits[label, n] = fit
        for j in range(count):
            k = model, f"{label} R^{first+j}", n
            roundoff[k] = math.fsum(abs(p[j])*e for p, e in zip(basis_polys, radii, strict=True))
    values[key] = fits[label, n][int(power)-first]
write_csv("interpolation.csv", [dict(observable=k[1], power=k[2], half_ulp_propagated=v)
                                  for k, v in roundoff.items()])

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
