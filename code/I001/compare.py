import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7cf087d7c9dceb234b7f002b18ce02f1cdb653b126b25c78d2ab4e06fe8c9fae"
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

"""Tables I and II combine symmetry-related displacements into single harmonics."""
import csv
import json
import math
from fractions import Fraction

import glc

with open("result.json") as f:
    data = json.load(f)


def orbit(x, y):
    return 1 if x == 0 else 4 if y == 0 or x == y else 8


values, groups = {}, {}
for (i, j, z), row in data["hopping"]:
    assert z == 0 and len(row) == 11
    # The Néel cell vectors in square coordinates are (1,1) and (1,−1).
    r = tuple(sorted((abs(i+j), abs(i-j)), reverse=True))
    groups.setdefault(r, []).append(row)
for (x, y), rows in groups.items():
    assert len(rows) == orbit(x, y)
    for n in range(x+y, 11, 2):
        values["square", f"4*t({x},{y})", n] = 4*math.fsum(row[n] for row in rows)

# E(0)=C, and E''(0)=2D in radians. Eq. (3) gives B=2CD.
gap = [math.fsum(row[n] for _, row in data["hopping"]) for n in range(11)]
curvature = [-math.fsum((d[0]+d[1])**2*row[n] for d, row in data["hopping"]) for n in range(11)]
b = [math.fsum(gap[j]*curvature[n-j] for j in range(n+1)) for n in range(11)]
for n in range(0, 11, 2):
    values["Gamma", "gap", n] = gap[n]
    if n:
        values["Gamma", "B", n] = b[n]
for p, q in [(2, 2), (2, 3), (3, 2)]:
    value = glc.pade(b[::2][:p+q+1], p, q).evaluate(1)
    values[f"pade_{p}_{q}", "B", 2*(p+q)] = value
    values[f"pade_{p}_{q}", "velocity", 2*(p+q)] = math.sqrt(value)

# Table II uses the transverse sum, with no factor of four. Invert its Fourier series.
weights = data["weights"]
size = math.isqrt(len(weights))
assert size == 20 and all(len(row) == 10 for row in weights)
for x in range(10):
    for y in range(min(x, 9-x)+1):
        phase = [math.cos(math.tau*(x*i+y*j)/size) for i in range(size) for j in range(size)]
        for n in range(x+y, 10, 2):
            a = math.fsum(c*row[n] for c, row in zip(phase, weights)) / size**2
            values["square", f"A({x},{y})", n] = orbit(x, y)*a
for n in range(10):
    total = math.fsum(v for (_, key, k), v in values.items() if k == n and key.startswith("A("))
    assert abs(total-weights[0][n]) < 2e-12
    assert abs((-1)**n*total-weights[210][n]) < 2e-12

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
assert len(values) == len(rows) == 143
for row in rows:
    value = values.pop((row["model"], row["observable"], int(row["power"])))
    diff = value - float(Fraction(row["source"]))
    row.update(actual=value, residual=diff, status="match" if abs(diff) <= float(row["tolerance"]) else "mismatch")
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
