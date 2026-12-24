import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8acbcfadea3e53ebe6d0bd0cfe76f1a8c235684ad749ce3c2c1a4cb679f923d4"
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

"""Eqs. (2.2)–(2.6) and Table 1. XY pair correlations and spherical moments on cubic lattices."""

import json
from fractions import Fraction as F
from math import fsum


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for k, (rows, e, check) in data.items():
    z = 6 if k == "sc" else 8
    for i in range(1, 10, 2):
        values[k, "first", i] = float(-2 * F(e[i]) / z)
    vals = []
    for row in rows:
        d = row["delta"]
        v = [x[0] for x in row["coefficients"]]
        r2 = sum(x * x for x in d) if k == "sc" else sum((sum(d) / 2 - x) ** 2 for x in d)
        vals.append((v, r2))
        if r2 == (1 if k == "sc" else 0.75):
            for i in range(1, len(v), 2):
                require(abs(v[i] - values[k, "first", i]) < 1e-11, "energy cross-check")
        if r2 == (2 if k == "sc" else 1):
            for i in (2, 4, 6):
                values[k, "second", i] = v[i]
    for i in range(1, len(vals[0][0])):
        for l in (1, 2):
            values[k, "r" + str(2 * l), i] = fsum(v[i] * r**l for v, r in vals)
    terms = []
    for row in check:
        u = [d + (row["b"] - row["a"]) / 2 for d in row["delta"]]
        r2 = sum((sum(u) - x) ** 2 for x in u) if k == "sc" else sum(x * x for x in u)
        terms.append(r2 * r2 * row["coefficients"][5][0] / 2)
    require(abs(fsum(terms) - values[k, "r4", 5]) < 1e-9, "two-site radial sum")

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(F(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
