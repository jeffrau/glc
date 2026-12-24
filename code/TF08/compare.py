import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b22fe6ae069970f3b496d19daf0a118a564a985cad8a5b6f3c739dc9066876b0"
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

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
from numpy.polynomial import Polynomial, Chebyshev
import numpy as np

def powers(samples, column=1):
    x, y = np.array(samples).T[[0, column]]
    return Chebyshev.fit(x,y,len(x)-1).convert(kind=Polynomial).coef[:6]

values = {}
for name, (grid, check) in data.items():
    a, b = powers(grid), powers(check)
    for k in range(6):
        values[name,"a",k] = b[k]
for r in targets:
    grid, check = data[r["model"]]
    k = int(r["power"])
    assert abs(powers(grid)[k]-powers(check)[k]) < float(r["tolerance"])

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
