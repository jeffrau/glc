import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "af87af47dc9ab7e77969f494051c12786babeff9dd79068966d73499ae34209c"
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

"""Recover Appendix B by polynomial interpolation and check Eq. (4.1) directly."""
import csv
import json
from fractions import Fraction as F


def interpolate(points):
    poly, basis = [], [F(1)]
    for x, y in points:
        correction = (y - sum(v*x**j for j, v in enumerate(poly))) / sum(
            v*x**j for j, v in enumerate(basis))
        poly = [v + correction*b for v, b in zip(poly + [0], basis)]
        basis = [a - x*b for a, b in zip([0] + basis, basis + [0])]
    return poly


with open("result.json") as f:
    grid = {tuple(map(int, key.split(","))): series for key, series in json.load(f).items()}
values = {}
for kind in ("c", "d"):
    for n in range(1, 14):
        data = {k: F(s[kind][n]) for k, s in grid.items()}
        values["equal", kind, n] = data[1, 1]
        if n == 1:
            continue
        # The Curie factor β leaves n−1 exchanges in c_n. Eq. (B.1) prints
        # one extra J1 for c_n. Compare the listed coefficients of (B.2) and (B.3).
        degree = n - (kind == "c")
        points = [(F(b, a), y / a**degree) for (a, b), y in data.items() if a]
        assert len({x for x, _ in points}) >= degree + 1
        coeff = interpolate(points[:degree+1])
        # J1=0 determines the highest coefficient independently. Leave out
        # every other direction in turn and recover the same polynomial.
        top = data[0, 1]
        assert coeff[-1] == top
        for omit, _ in points:
            rest = [(x, y - top*x**degree) for x, y in points if x != omit]
            assert interpolate(rest[:degree]) + [top] == coeff
        for x, y in points:
            assert sum(v*x**j for j, v in enumerate(coeff)) == y
        for j, value in enumerate(coeff):
            values["appendix", f"{kind}_{j}", n] = value

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
assert len(values) == len(rows) == 218
for row in rows:
    value = values.pop((row["model"], row["observable"], int(row["power"])))
    diff = value - F(row["source"])
    row.update(actual=str(value), residual=str(diff),
               status="match" if abs(diff) <= F(row["tolerance"]) else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
