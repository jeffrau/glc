import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "efc4623a0d630a96cfb4d8eccd6400ece1ce096c86d191bffccaa5f71851c97f"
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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Appendices 2–3, Eqs. (A9)–(A11). XXZ series through fifth order."""
import json
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

# The response is χ/β. Integrate −E = d(log Z)/dβ to recover the free-energy coefficients.
values = {}
for model, (energy, chi) in data.items():
    for n in range(1, 6):
        values[model, "chi", n] = (Fraction(chi[n+1]))
        if n >= 2:
            values[model, "logZ", n] = (-Fraction(energy[n-1]) / n)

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
