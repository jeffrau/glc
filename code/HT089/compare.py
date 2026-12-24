import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "514f5bec3f56d6a8a2bef4986d943ab627718bc40ae1c18e3ceecb5f6ab8ac23"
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

"""Opechowski’s 1937 expansion with its 1939 correction.
Eqs. (2), (45), (54), inverse series on p. 195 and the appended correction on p. 1112.
"""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for lattice, (log_z, chi) in data.items():
    normalized = list(map(Fraction, chi[1:]))
    require(normalized[0] == 1, "Pauli normalization")
    if lattice in ("fcc", "hcp"):
        for n in range(1, 4):
            values[lattice, "E", n] = (-(n + 1) * Fraction(log_z[n + 1]))
        for n in range(1, 5):
            values[lattice, "chiT", n] = (normalized[n])
    else:
        inverse = [Fraction(1)]
        for n in range(1, 4):
            inverse.append(-sum(normalized[n - i] * inverse[i] for i in range(n)))
            values[lattice, "inverse", n] = (inverse[n])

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
