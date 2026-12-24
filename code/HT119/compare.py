import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f59ec15739c49e85b2876edbddb281d270f0bbca96cc6dbc398c8191fae2239c"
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

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Full spatial range of the chain, square and SC moments.
Tables IV–VI, pp. 2067–68.
"""
import json
from fractions import Fraction



def collect(rows, bcc=False):
    values = {}
    for row in rows:
        a, b, c = row["delta"]
        xyz = (-a+b+c, a-b+c, a+b-c) if bcc else (a, b, c)
        key = "".join(map(str, sorted(map(abs, xyz), reverse=True)))
        v = [Fraction(re) for re, im in row["coefficients"][::2]]
        require(values.setdefault(key, v) == v, "cubic equivalents")
    return values


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

moments = {k: collect(v, k.startswith("bcc")) for k, v in data.items()}
values = {}
grid = (0, .5, 1, 1.5, 2)
for row in references:
    label, obs = row["model"], row["observable"]
    lattice, key = label.split(",")
    n = int(row["power"])
    if obs == "total":
        value = moments[f"{lattice},1"][key][n//2]
    else:
        # The nth moment is a polynomial in J∥² of degree n/2 − 1.
        samples = {z: moments[f"{lattice},{z}"][key][n//2] for z in grid}
        nodes = grid[:n//2]
        coeff = interpolate([Fraction(z)**2 for z in nodes], [samples[z] for z in nodes])
        for z, measured in samples.items():
            predicted = sum(a*Fraction(z)**(2*i) for i, a in enumerate(coeff))
            require(predicted == measured, "degree")
        value = coeff[int(obs[1:])//2]
    values[label, obs, n] = float(value)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
