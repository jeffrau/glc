import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a24999a4ff7f7121f62179f008308647f05f84ef986e76e2fc6a664be338d688"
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

"""Appendices I and II. Recover powers of alpha=J2/J1 at X=3/4."""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    series = json.load(f)

# Lagrange interpolation in k. Check the eighth node independently.
basis = {}
for node in range(-3, 4):
    poly = [Fraction(1)]
    for k in range(-3, 4):
        if k != node:
            poly = [(a-k*b)/(node-k) for a,b in zip([0]+poly, poly+[0])]
    basis[node] = poly

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as out:
    rows = csv.DictReader(f)
    writer = csv.DictWriter(out, rows.fieldnames+["actual","residual","status"])
    writer.writeheader()
    for row in rows:
        model, n = row["model"], int(row["power"])
        p = int(row["observable"].split("_")[1])
        values = {int(k): Fraction(v[n]) for k,v in series[model].items()}
        a = [sum(values[k]*basis[k][r] for k in basis) for r in range(7)]
        assert abs(sum(c*4**r for r,c in enumerate(a))-values[4]) < 1e-6
        # Uniform uses 2Sz and J1=1. Staggered uses Sz and J1=3.
        actual = a[p] if model.endswith("uniform") else float(4*a[p]/3**(n-p))
        residual = actual - Fraction(row["source"])
        status = "match" if abs(residual) <= Fraction(row["tolerance"]) else "outside"
        writer.writerow(dict(row, actual=actual, residual=residual, status=status))
