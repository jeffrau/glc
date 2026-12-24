import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "060b404c937668b4ad8ca30f9b0415632586143cac54c39fc1f9c8eba59837a3"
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

from collections import defaultdict

def interpolate(nodes, values):
    # Newton differences in J2/J1. Rational operations preserve exact inputs.
    d = list(values)
    for i in range(1, len(d)):
        for k in range(len(d)-1, i-1, -1):
            d[k] = (d[k]-d[k-1])/(nodes[k]-nodes[k-i])
    coeff = [d[-1]]
    for i in reversed(range(len(d)-1)):
        coeff = [u-nodes[i]*v for u, v in zip([d[i]]+coeff, coeff+[0])]
    return coeff


def recover(grid, degree):
    if degree == 0:
        return [grid[1, 0]]
    top = grid[0, 1]  # J1=0 fixes the coefficient of J2^degree.
    finite = sorted((Fraction(b, a), (value-top*b**degree)/a**degree)
                    for (a, b), value in grid.items() if a)
    nodes, values = zip(*finite[:degree])
    return interpolate(nodes, values)+[top]


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")
orders = {"0.5":8, "1":7, "1.5":7, "2":6, "2.5":6}
grids = defaultdict(dict)
for name, result in data.items():
    spin, a, b = name.split(":")
    a, b = int(a), int(b)
    n = {(0.5, 1, 0): 9, (0.5, 0, 1): 11}.get((float(spin), a, b), orders[spin])
    require(result["computed_order"] == n, name)
    for label, key in [("c", "susceptibility_per_site"), ("d", "heat_capacity_over_kB_per_site")]:
        series = result["series"][key]["coefficients"]
        require(len(series) == n+1-(label == "c"), name)
        for k in range(1, min(len(series), 11)):
            grids[spin, label, k][a, b] = Fraction(series[k])

resolved = {}
for (spin, label, n), grid in grids.items():
    degree = n-(label == "c")
    if n == 1 and label == "d":
        degree = 0  # The source prints a single zero, with no exchange factor.
    if n <= orders[spin]-(label == "c"):
        require(len(grid) == orders[spin]+1, (spin, label, n))
        coeff = recover(grid, degree)
        for (a, b), actual in grid.items():
            terms = [v*a**(degree-i)*b**i for i, v in enumerate(coeff)]
            limit = 0 if spin == "0.5" else 2e-11*(1+sum(map(abs, terms)))
            require(abs(sum(terms)-actual) <= limit, (spin, label, n, a, b))
        for i, v in enumerate(coeff):
            resolved[spin, label, n, degree-i, i] = v
    else:
        # Only the pure axes are determined beyond the complete two-shell grid.
        for (a, b), v in grid.items():
            require(spin == "0.5" and a+b == 1, (spin, a, b))
            resolved[spin, label, n, degree*a, degree*b] = v
values = {}
for row in references:
    model, label, n = row["model"], row["observable"], int(row["power"])
    spin, j1, j2 = model.split("_")[1:]
    x = resolved.pop((spin[1:], label, n, int(j1[3:]), int(j2[3:])))
    values[model, label, n] = x if spin[1:] == "0.5" else float(x)
# All omitted homogeneous terms are zero. Compare separately without credit.
for (s, l, n, i, j), x in resolved.items():
    require(l == "d" and i == 1 and j == n-1, (s, l, n, i, j))
    scale = max(abs(y) for y in grids[s, l, n].values())
    require(abs(x) <= (0 if s == "0.5" else 2e-12*scale), (s, n, x))
comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = Fraction(row["source"]) if isinstance(actual,Fraction) else float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
