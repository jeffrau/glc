import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "a13db32d63f038e38d466af7bac52f6cf904e7f59aab0c5e12474ca440766079",
    "square12-reference.csv": "58ffa028f1f22e7f90ae10a9666374e6e0213bf8ba6000036f5abdcfdbb78e80",
    "triangle-printed.csv": "88c4583e1fff887d4226277143bbf7c71967bfb58d031497d04192f6ac9a2d0d",
    "triangle-reference.csv": "09dd01aa7ce52578d1d06ecc3f82fc1a3b069229400221ea9409fbeaaf5fd51a"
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

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Table 1. Susceptibility in powers of βJ₁ and βJ₂.
    Recover coupling monomials by interpolation and read direct per-spin coefficients.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    with open("base-source.json", encoding="utf-8") as stream:
        metadata = json.load(stream)
    orders = metadata["orders"]
    require(set(data) == set(orders), "Missing or unexpected calculations")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
    values = {}
    for key in keys:
        model, obs, n = key
        if model.startswith("grid_"):
            values[key] = grid_value(data, model, obs, n)
        else:
            values[key] = coefficients(data[model], obs)[n]

    assert len(references)

    comparisons = []
    for row in references:
        actual = float(values[row["model"], row["observable"], int(row["power"])])
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_square12():
    """Compare the GLC series with the local source transcription."""
    import json
    from fractions import Fraction as F

    with open("result.json") as f:
        data = json.load(f)["square12"]
    values, printed = {}, {}
    with open("square12-source.json") as f:
        source = json.load(f)
    require(len(data["chi"]) == 14 and len(data["C"]) == 15, "Thermal order")
    require(data["chi"][1] == 0.25, "Curie coefficient")
    x = data["chi"][13]  # Tχ at degree 12.
    # The series at vanishing diagonal exchange reduces to the square model.
    target, = [F(a)/4 for i,j,a in source["data"] if i == 12 and j == 0]
    k = "grid_tri", "Tchi coupling^0", 12
    values[k], printed[k] = x, target

    targets = read_csv("square12-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        expected = F(row["source"])
        require(expected == printed[k], f"Source conversion changed for {k}")
        value = values[k]
        exact = isinstance(value, F)
        delta = value - (expected if exact else float(expected))
        status = "match" if abs(delta) <= F(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, exact=str(value) if exact else "", actual=float(value),
                                residual=float(delta), status=status))
    write_csv("square12-comparison.csv", comparisons)


check_square12()

def check_triangle():
    """Compare the tenth-degree Tχ polynomial and the available pure exchange terms."""
    from fractions import Fraction
    import json

    with open("result.json") as f:
        data = json.load(f)["triangle"]

    grid = {Fraction(j): vector(a, 10, j) for j, a in data["grid"].items()}
    nodes = [Fraction(x) for x in (1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 2, -2)]
    require(set(grid) == {0, *nodes}, "Missing triangular-lattice samples")
    for j, series in grid.items():
        close(series[0], 0.25, "Curie coefficient")
        close(series[1], -(2+j)/8, "Exchange directions")


    def endpoint(observable, n, diagonal):
        # J = 0 gives a unit chain. J′ = 0 gives a square lattice at exchange −4.
        lattice, exchange = ("chain", 1) if diagonal else ("square", -4)
        key = "susceptibility" if observable == "Tchi" else "heat_capacity_over_kB"
        row = data[lattice][key + "_per_site"]
        power = n + (observable == "Tchi")
        require(row["known_order"] >= power, f"Missing {lattice} power {power}")
        return Fraction(row["coefficients"][power]) / exchange**n


    # Fix the highest power from the independent chain, leaving degree nine.
    lead = endpoint("Tchi", 10, True)
    tail = [Fraction(grid[x][10]) - lead * x**10 for x in nodes]
    terms = monomials(nodes, tail) + [lead]
    close(float(terms[0]), grid[0][10], "Unused J′ = 0 sample")
    close(float(terms[0]), float(endpoint("Tchi", 10, False)), "Exact square limit")
    values = {("grid_tri", f"Tchi coupling^{j}", 10): float(c) for j, c in enumerate(terms)}
    for kind, n, j in [("Tchi", 11, 0), ("Tchi", 11, 11), ("Tchi", 12, 12)]:
        values["grid_tri", f"{kind} coupling^{j}", n] = float(endpoint(kind, n, j == n))

    # Keep the source normalization separate from the extraction above.
    targets = {}
    for row in read_csv("triangle-printed.csv"):
        kind = row["kind"]
        i, j = int(row["axial"]), int(row["diagonal"])
        n = i + j
        normalized = Fraction(row["raw"]) / 4
        targets["grid_tri", f"{kind} coupling^{j}", n] = normalized
    require(targets.keys() == values.keys(), "Source powers")
    for x in grid:
        expected = sum(targets["grid_tri", f"Tchi coupling^{j}", 10] * x**j for j in range(11))
        require(abs(Fraction(grid[x][10]) - expected) <= 2e-13 + 2e-12*abs(expected),
                f"Direct check at J′ = {x}")

    references = read_csv("triangle-reference.csv")
    assert len(references)
    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        key = row["model"], row["observable"], int(row["power"])
        require(Fraction(row["source"]) == targets[key], "Reference normalization changed")
        residual = actual - float(targets[key])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("triangle-comparison.csv", comparisons)


check_triangle()
