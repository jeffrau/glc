import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d3538d4725950fd5b92760b60fdad6cff5b87b4b1d68559a2185323797d3625e"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def key(row):
    return (row['model'], row['observable'], int(row['power']))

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

"""Separate the field and hopping powers. Keep the main text and appendix independent."""
import json
from fractions import Fraction



def coefficients(data, n):
    # Lagrange interpolation in t² on the integer grid in reproduce.py.
    c = [Fraction(0)] * 5
    for i in range(5):
        y = Fraction(data[str(i)][n])
        poly = [y]
        for j in range(5):
            if j == i:
                continue
            poly = [(a - j*j*b)/(i*i - j*j)
                    for a, b in zip([0]+poly, poly+[0])]
        c = [a+b for a, b in zip(c, poly)]
    require(not any(c[n//2+1:]), f"Unexpected hopping power at β^{n}")
    return c


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)
references = read_csv("reference.csv")

require(set(data) == set("01234") and all(len(v) == 9 for v in data.values()), "Grid changed")
# χcsr/q² = t/(2β) ∂t log Z per site. Recover coefficients at fixed u = βμ.
# A multiplies β t² and B multiplies β³ t⁴.
c = {n: coefficients(data, n) for n in range(2, 9, 2)}
a0, a2, a4, a6 = [c[n][1] for n in (2, 4, 6, 8)]
b0, b2, b4 = [2*c[n][2] for n in (4, 6, 8)]
# δ = tanh(u/2). Re-expand in δ² rather than u².
A = [a0, 4*a2]
B = [b0, 4*b2, 16*(b4 + 4*b2/24)]
require(a4 == -A[1]/24 and a6 == 17*A[1]/2880, "Higher powers of μ in A")
# m = 2 ∂u log Z. Invert m = δ + (βt)² D(δ) to hold density fixed.
D = [2*A[1], -2*A[1]]
fixed = [B[0], B[1] - 2*A[1]*D[0], B[2] - 2*A[1]*D[1]]
results = {}
for eq, values, powers, var in (("A4", D, (1, 3), "delta"), ("A7", A, (0, 2), "m"),
                                ("A8", B, (0, 2, 4), "delta"), ("A9", fixed, (0, 2, 4), "m")):
    for n, x in zip(powers, values, strict=True):
        results["square_XY", eq + "_" + var, n] = x

results["square_XY", "eq7_half_filling_beta", 3] = fixed[0]
values = results

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = Fraction(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
