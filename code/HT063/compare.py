import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b34749a62d3a8da6ffea3fcdc937f01c5c12bed783439af91c7e89ad5dbc4170"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Triangular-lattice antiferromagnet at high temperature.
Table I, p. 1631 and Eqs. (1)–(3).
"""
import json
from fractions import Fraction
from math import factorial, fsum


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

covariance, thermal = data
values = {}
structure_factor, length_squared = [], []

# Project onto the triangular ordering wavevector and divide by S order by order.
for n in range(8):
    terms = []
    for row in covariance:
        i, j, _ = row["delta"]
        phase = 1 if (2 * i + j) % 3 == 0 else -0.5
        terms.append((phase * row["coefficients"][n][0], i * i + i * j + j * j))
    structure_factor.append(fsum(x for x, r in terms))
    length_squared.append(
        (
            fsum(x * r for x, r in terms)
            - fsum(structure_factor[n - j] * length_squared[j] for j in range(n))
        )
        / structure_factor[0]
    )
    for key, v in [("4S", 4 * structure_factor[n]), ("4xi2", length_squared[n])]:
        values["tri", key, n] = v * factorial(n) * 4**n
for observable, key, scale in [("chi", "chi", 1), ("4E", "energy", 4)]:
    for n, v in enumerate(thermal[key]):
        values["tri", observable, n] = Fraction(v) * factorial(n) * 4**n * scale

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = Fraction(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
