"""Compare with Ho-Ting-Hun and Oitmaa, J. Phys. A 9, 2125 (1976), Eq. (7).

The paper expands the susceptibility per spin, χ = Σ_r <σ_0 σ_r>, in v = tanh(J/kT) and
w = tanh(J4/kT). Compared here are the terms vⁿw through v⁴. The terms without w are the series
of the first paper, J. Phys. A 8, 1920 (1975).

GLC gives χ in powers of K = J/kT for t/K = 0, 1, ..., 4 (see reproduce.py). To fourth order in
t, the extra signs add p = t² - 8t⁴/3 to K and give w = -2t⁴, so that
    [t⁴] χ = [p²] χ - (8/3) [p] χ - 2 [w] χ,
where [x] is the coefficient of x. The first two follow from χ(K + p) at t = 0.
"""
import csv
import json
from fractions import Fraction
from math import comb

with open("result.json") as f:
    result = [[Fraction(c) for c in run] for run in json.load(f)]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(x, y):
    """Coefficients of the polynomial through the points (x, y)."""
    total = [0]*len(x)
    for xi, yi in zip(x, y):
        term = [yi]  # becomes yi Π_j (x - xj)/(xi - xj)
        for xj in x:
            if xj != xi:
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

t2 = [t*t for t in range(5)]  # Only even powers of t occur.
pure = result[0]              # t = 0
w_K = []                      # [w] χ in powers of K
for k in range(5):
    # With t = sK, the term Kᵏ t⁴ gives s⁴ at order k + 4.
    t4 = polynomial(t2, [run[k+4] for run in result])[2]
    p1 = (k+1) * pure[k+1]
    p2 = comb(k+2, 2) * pure[k+2]
    w_K.append((p2 - Fraction(8, 3)*p1 - t4)/2)

# K = arctanh v = v + v³/3 + v⁵/5 + ...
K = [0, 1, 0, Fraction(1, 3), 0]
w = [0]*5
power = [1, 0, 0, 0, 0]
for c in w_K:
    w = [a + c*b for a, b in zip(w, power)]
    power = [sum(power[j]*K[n-j] for j in range(n+1)) for n in range(5)]

for row in reference:
    calculated = w[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
