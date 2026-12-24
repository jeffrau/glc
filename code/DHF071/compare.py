import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "cfe90bc26ad14507a2a4e4287adca2f61a60c1b1e0d48f281a9aa674b373a5fe"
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

def gamma(r, a, b, n, signs=(1, 1, 1)):
    z = sum((complex(*h['coefficients'][n]) * math.prod((s ** d for s, d in zip(signs, h['delta']))) for h in r['hopping'] if (h['a'], h['b']) == (a, b)))
    if not math.isfinite(abs(z)) or abs(z.imag) > 1e-11:
        raise ValueError('Non-real Fourier coefficient at a real high-symmetry point')
    return z.real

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

"""Check the six independent coefficient ratios in the leading bandwidth in Fig. 6."""
import json
from fractions import Fraction
from math import comb


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(set(data) == {str(i) for i in range(-4, 5)}, "Expected nine ratios")
widths = {}
for i in range(-4, 5):
    gamma, edge = data[str(i)]
    require(gamma["q"] == [0, 0] and edge["q"] == [0.5, -0.5], "Wrong cut")
    x, = gamma["branches"]
    y, = edge["branches"]
    require(x["multiplicity"] == y["multiplicity"] == 6, "Triplets should coincide here")
    require(gamma["known_order"] == edge["known_order"] == 6, "Missing sixth order")
    for n in range(6):
        close(x["energy"][n], y["energy"][n], "Dispersion below sixth order")
    widths[i] = y["energy"][6] - x["energy"][6]
# The paper states proportionality only. The y=0 result sets the scale.
scale = widths[0]
require(scale > 0, "Missing bandwidth")
nodes = [-4, -3, -2, 0, 2, 3, 4]
poly = monomials([Fraction(i, 4) for i in nodes], [widths[i]/scale for i in nodes])
close(float(poly[0]), 1, "Normalization")
rows = []
for i, value in widths.items():
    r = i/4
    expected = scale*(1-r)**6
    fit = scale*sum(float(c)*r**j for j, c in enumerate(poly))
    close(fit, value, "Independent exchange ratio")
    close(expected, value, "Fig. 6 proportionality")
    rows.append(dict(ratio=r, width=value, predicted=expected, residual=value-expected,
                     interpolated=fit, held_out=i not in nodes))
write_csv("widths.csv", rows)

results = {("modified_dimers", "normalized_width", n): (float(poly[n]), (-1)**n*comb(6, n))
           for n in range(1, 7)}

for row in references:
    key = row["model"], row["observable"], int(row["power"])
    require(int(row["source"]) == results[key][1], "Wrong binomial coefficient")
values = {key: actual for key, (actual, _) in results.items()}

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
