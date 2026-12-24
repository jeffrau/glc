"""Appendix D. Solve for the coefficients of (J₂/J₁)^a (Jd/J₁)^b exactly."""
import csv
import json
from fractions import Fraction as F
from math import factorial

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['series', 'n', 'a', 'b', 'eq', 'reference', 'origin'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 3, 4, 6]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "9e440ee2d5d550d551e66695f0d13f04cf771fe9c11fa860218668b8c2e1a7fb":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    points = json.load(f)

def normalize(row, series, n):
    # The expansion uses (βJ₁/2)^n/n! and the Curie constant is 1/4.
    term = 4*F(row["chi"][n+1]) if series == "p" else F(row["C"][n])
    return 2**n * factorial(n) * term

def fit(samples, powers):
    matrix = [[F(x**a * y**b) for a, b in powers] + [z]
              for x, y, z in samples[:len(powers)]]
    for j in range(len(powers)):
        i = next(i for i in range(j, len(matrix)) if matrix[i][j])
        matrix[i], matrix[j] = matrix[j], matrix[i]
        pivot = matrix[j] = [t/matrix[j][j] for t in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [v - row[j]*w for v, w in zip(row, pivot)]
    poly = {p: row[-1] for p, row in zip(powers, matrix, strict=True)}
    assert len(samples) > len(poly)
    for x, y, z in samples:
        assert sum(c*x**a*y**b for (a, b), c in poly.items()) == z
    return poly

terms = {}
for series, shift in [("p", 2), ("q", 0)]:
    for order, axis in [(8, None), (9, 1), (9, 2), (10, 2), (13, 0)]:
        subset = [r for r in points if r["order"] == order and
                  (not axis or r["J"][3-axis] == 0)]
        for n in range(order - shift + 1):
            samples = [(*r["J"][1:], normalize(r, series, n)) for r in subset]
            if axis == 0:
                poly = {(0, 0): samples[0][-1]}
            else:
                powers = [(a, k-a) for k in range(n+1) for a in range(k+1)
                          if axis is None or (a == k if axis == 1 else a == 0)]
                poly = fit(samples, powers)
            for (a, b), value in poly.items():
                assert terms.setdefault((series, n, a, b), value) == value

with open("reference.csv") as f, open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["series","n","a","b","eq","reference","origin","actual","residual","decision"])
    for s, n, a, b, eq, ref, origin in list(csv.reader(f))[1:]:
        value = terms.get((s, int(n), int(a), int(b)))
        diff = value - F(ref) if value is not None else None
        status = "open" if diff is None else "outside" if diff else "inside"
        writer.writerow([s, n, a, b, eq, ref, origin, value, diff, status])
        if status == "outside":
            print(eq, s, n, a, b, diff)
