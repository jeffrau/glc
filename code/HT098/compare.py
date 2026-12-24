import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a638ad0d7c6bc08f0670f24ee5a93b5b9a20f9663f14d44f9242f1a2278a28c8"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

"""Recover the two-shell exchange polynomial and the equal-coupling entries."""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    series = json.load(f)

# Lagrange basis on six integer nodes. Check the remaining sample at alpha = 3.
basis = {}
for node in range(-3, 3):
    poly = [Fraction(1)]
    for k in range(-3, 3):
        if k != node:
            poly = [(a-k*b)/(node-k) for a,b in zip([0]+poly, poly+[0])]
    basis[node] = poly

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as output:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(output, rows.fieldnames + ["actual", "residual", "status"])
    writer.writeheader()
    for row in rows:
        name, n = row["model"], int(row["power"])
        obs, _, degree = row["observable"].partition("_")
        lattice = name.removesuffix("123").removesuffix("12")
        values = {k: Fraction(v[obs][n])*2**n*factorial(n) for k,v in series[lattice].items() if n < len(v[obs])}
        if degree:
            a = [sum(values[str(k)]*basis[k][r] for k in basis) for r in range(6)]
            assert sum(c*3**k for k,c in enumerate(a)) == values["3"]
            actual = a[int(degree)]
        else:
            actual = values["three" if name.endswith("123") else "1"]
        residual = actual - Fraction(row["source"])
        writer.writerow(dict(row, actual=actual, residual=residual,
                             status="match" if not residual else "outside"))
