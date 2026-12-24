import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f55cb326968aced04c660baeb0073e77f6d5e08112d3a83bbd53bd118c1886e9"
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

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""FCC sixth moment in real and reciprocal space.
Table 3 and Eq. (2), p. 369.
"""
import json
from itertools import permutations
from math import cos, fsum, pi, prod


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for row in data["space"]:
    a, b, c = row["delta"]
    key = "".join(map(str, sorted(map(abs, (b + c, c + a, a + b)), reverse=True)))
    moment = row["coefficients"][6][0]
    require(values.setdefault((key, "space", 6), moment) == moment, "FCC orbit")
    values[key, "Fourier", 6] = moment * 2 ** (3 - key.count("0")) / 16
for q, measured in data.items():
    if q == "space":
        continue
    terms = [
        moment * prod(cos(pi * int(i) * int(j) / 4) for i, j in zip(q, displacement))
        for (key, observable, n), moment in values.items()
        if observable == "Fourier"
        for displacement in set(permutations(key))
    ]
    require(abs(fsum(terms) - measured / 16) < 1e-9, "Fourier normalization")

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
