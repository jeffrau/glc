import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "40440f26cd5a7a313a67465a07f4de428d53ec24fcdc75a73ec8c2d5b7d98660"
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

def require(condition, message):
    if not condition:
        raise ValueError(message)

def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

from fractions import Fraction

def interpolate(x, y):
    # Newton divided differences followed by conversion to powers of j.
    a = y.copy()
    for k in range(1,len(x)):
        for j in range(len(x)-1,k-1,-1):
            a[j] = (a[j]-a[j-1])/(x[j]-x[j-k])
    p = [a[-1]]
    for j in reversed(range(len(x)-1)):
        p = [u-x[j]*v for u,v in zip([0]+p,p+[0])]
        p[0] += a[j]
    return p

values = {}
models = {}
for key, series in data["thermal"].items():
    model, j = key.rsplit(",", 1)
    models.setdefault(model, {})[int(j)] = series

# At total degree p, the field and energy coefficients are polynomials
# in j = 8J of degree at most p. Leave each node out in turn.
def polynomial(grid, field, index, p):
    nodes = sorted(grid)
    results = []
    for omit in nodes:
        x = [j for j in nodes if j != omit]
        row = interpolate([Fraction(j) for j in x], [Fraction(grid[j][field][index]) for j in x])
        value = sum(v * omit**n for n, v in enumerate(row[:p+1]))
        assert abs(float(value) - grid[omit][field][index]) < 2e-10
        results.append(row)
    return results[-1]

for model, grid in models.items():
    for p in range(5):
        chi = polynomial(grid, 0, p+1, p)
        for n in range(min(p,4)+1):
            values[model, f"chi{n}_{p}", p] = float(chi[n])

import numpy as np
def thermal_coefficients(samples):
    # Fit each cell sum separately. At power n, every connected contribution
    # fits on n+1 sites, even when two local field derivatives are taken.
    def fit(radius, rows):
        x = np.array([row[0] for row in rows])
        y = np.array([row[1:] for row in rows])
        shape = y.shape
        flat = y.reshape(len(x), -1)
        mean = flat.mean(axis=0)
        matrix = np.polynomial.chebyshev.chebvander(x/radius, len(x)-1)
        c = np.linalg.solve(matrix, flat-mean)
        c[0] += mean
        for u, *check in samples[-1][1]:
            err = np.polynomial.chebyshev.chebval(u/radius, c) - np.ravel(check)
            assert np.max(np.abs(err)) < 1e-8
        degree = len(x)-1
        basis = np.eye(len(x))
        transform = np.array([np.pad(np.polynomial.chebyshev.cheb2poly(row), (0, degree-n))
                              for n, row in enumerate(basis)]).T
        powers = (transform @ c).reshape(shape)
        precision = shape[2]
        for n in range(precision):
            powers[n] /= radius**n
            assert np.max(np.abs(powers[n,:,n:] - powers[n,:,n:n+1])) < 2e-6
        return np.array([powers[n, :, n] for n in range(precision)])
    a, b = [fit(radius, rows) for radius, rows in samples[:2]]
    assert np.max(np.abs(a-b) / np.maximum(1, np.abs(b))) < 2e-6
    return b


for model, samples in data["samples"].items():
    fixed = thermal_coefficients(samples)
    for j, beta in enumerate([.5, 1, 2]):
        for n, (chi,) in enumerate(fixed):
            values[f"{model}@{beta}", "long", n] = chi[j]

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = float(values[key])
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

    # Sensitivity only. Remove the isolated R³z³γ₃ term in C₃₂, leaving
    # every neighboring polynomial and the primary residual unchanged.
    model, obs, n = key
    if model.startswith("fcc,") and obs == "long" and n in (3, 4):
        import math
        ratio, beta = map(float, model.split(",")[1].split("@"))
        h = 1 + math.exp(-beta)/2
        extra = 48 * ratio**3 * beta * (beta/12)**3 / ((2*beta)**2 * h**4)
        if n == 4:
            extra *= 4*beta/h
        print(model, n, "Residual without the isolated term", delta + extra)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
