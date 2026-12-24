import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "95eac6e0381b340893970a2f1dd7cf8d53d2d8f2c11623d0101ec3db577d0118"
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

"""Uniform susceptibility and inverse series.
Tables 1–2 and energy from Eq. (10), pp. 1165–66.
"""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for lattice, (row, energy) in data.items():
    for n in range(1,5):
        values[lattice,"E",n] = Fraction(energy[n])
    normalized = [4 * Fraction(v) for v in row[1:]]
    require(normalized[0] == 1, "Curie term")
    inverse = [Fraction(1)]
    for n in range(1, 6):
        inverse.append(-sum(normalized[n - i] * inverse[i] for i in range(n)))
        values[lattice, "a", n] = (normalized[n])
        values[lattice, "b", n] = (inverse[n])

references = read_csv("reference.csv")

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = (Fraction(row["source"]))
    residual = actual - source
    tolerance = Fraction(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
