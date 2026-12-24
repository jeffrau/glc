import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7ebc3d7f81b29b42c8e672b3ab6ece77612cf2c3348b7f1c5dcbb7c5c8a57ee6"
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

targets_by_key = {(r["model"], r["observable"], int(r["power"])): r for r in targets}
assert len(targets_by_key) == len(targets)
values = {}
import math
zero, (grid, check) = data
for n,x in enumerate(zero):
    values["fcc","b",n] = x/2
for column,h in enumerate((1,2,4,6),1):
    a, b = powers(grid,column), powers(check,column)
    for n in range(6):
        values[f"fcc{h}","b",n] = b[n]
        row = targets_by_key[f"fcc{h}", "b", n]
        assert abs(a[n]-b[n]) < float(row["tolerance"])
        # Eq. (27) completes negative m by parity.
        total = 0
        for j,coeff in enumerate(json.loads(row["P"])):
            for k,x in enumerate(coeff):
                u = ((n+1)/2-k)*h
                total += x*h**j*(math.exp(u)+((-1)**(n+j+1)*math.exp(-u) if u else 0))
        y = total/int(row["D"])/(2*math.cosh(h/2))**(n+1)
        assert math.isclose(y,float(row["source"]),rel_tol=1e-13)
from fractions import Fraction

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
