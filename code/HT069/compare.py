import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "70d4ae747f608459a1f5b1183c2920debe012c5e03872a2ec83403c4b223a9ea"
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

"""Eqs. (4)–(8). Heat and differential response in a transverse field."""

import json
from fractions import Fraction as F


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for k, row in data.items():
    if k.startswith("control"):
        continue
    e, x, z = row
    if k.startswith("0.5,"):
        t = data["control" + k[3:]]
        for terms, obs in [(e, "energy"), (x, "susceptibility")]:
            exact = t[obs + "_per_site"]["coefficients"]
            require(all(abs(a - float(F(b))) < 2e-13 for a, b in zip(terms, exact)), "rotated GMP")
    # C4(h) − C4(0) follows from integrating its second derivative twice.
    e0, x0, _ = data[k.rsplit(",", 1)[0] + ",0"]
    h = float(k.split(",")[-1])
    require(abs(-3 * (e[3] - e0[3]) - 4 * h * h * (5 * x0[3] + x[3])) < 1e-9, "field derivative")
    s = float(k.split(",")[0])
    for n in range(3):
        values[k, "heat", n] = -(n + 1) * e[n + 1]
    for label, terms in [("x", x), ("z", z)]:
        for n in range(4):
            values[k, label, n] = 3 * terms[n + 1] / (s * (s + 1))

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
