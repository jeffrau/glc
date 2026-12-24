import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "566c4564184e2c6973159ab67032013cc3fde5cb1798302ab17887895675b293"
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


"""Separate homogeneous XYZ monomials in the printed even moments."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

nodes = range(-5, 6)

def polynomial(values):
    # Newton differences on consecutive integers, converted to ordinary powers.
    terms = list(map(Fraction, values))
    for d in range(1, len(nodes)):
        for j in range(len(nodes)-1, d-1, -1):
            terms[j] = (terms[j] - terms[j-1])/d
    for i in range(len(nodes)-2, -1, -1):
        for j in range(i, len(nodes)-1):
            terms[j] -= nodes[i]*terms[j+1]
    return terms

values = {}
for n in range(6):
    for p in range(2, 11, 2):
        grid = [[data[f"{y},{z}"][n][p] for z in nodes] for y in nodes]
        assert all(v.is_integer() and abs(v) < 2**53 for row in grid for v in row)
        columns = zip(*(polynomial(row) for row in grid))
        test = 0
        for c, column in enumerate(columns):
            for b, coeff in enumerate(polynomial(column)):
                if coeff:
                    a = p-b-c  # Total degree p fixes the missing Jx power.
                    assert a >= 0 and coeff.denominator == 1
                    values[f"bulk {n}", f"Jx{a} Jy{b} Jz{c}", p] = int(coeff)
                    test += coeff * 6**b * (-3)**c
        assert test == data["6,-3"][n][p]

for row in rows:
    actual = values.pop((row["model"], row["observable"], int(row["power"])))
    residual = actual - int(row["source"])
    row.update(actual=actual, residual=residual, status="match" if residual == 0 else "mismatch")
assert not values

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
