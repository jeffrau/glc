import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "76eb59b20e1cb156de9ab1e775ea7a0c6c64f2b4e22786784913c55a72f336c7"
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

"""Normalized Kubo moment series for cubic magnets.
Tables I and II, pp. 1590–1591.
"""
import json
from math import fsum


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for model, (second, inverse, variance, current, chi) in data.items():
    for n in range(4):
        check = fsum(second[j] * chi[n - j] / chi[0] for j in range(n + 1))
        require(abs(current[n + 1] / current[1] - check) < 2e-10, "independent current response")
        values[model, "M2", n] = second[n]
        values[model, "inverse", n] = inverse[n]
    values[model, "M4", 0] = 1
    values[model, "M4", 1] = (variance[3] - current[4]) / (variance[2] - current[3]) - chi[1] / chi[0]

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
