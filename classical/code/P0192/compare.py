"""Compare with Farrell, Morita and Meijer, J. Chem. Phys. 45, 349 (1966), Sec. VI.

The last equation of Sec. VI is the free energy per site at fixed long-range order λ = <U>,
    -βF/L = βHλ - ½[(1+λ) ln(1+λ) + (1-λ) ln(1-λ) - 2 ln 2] + Σ_n G_n(λ) Kⁿ,  n ≤ 6.
The G_n are polynomials in λ² that contain the numbers of closed polygons v_mn on the lattice.
The reference values are their coefficients with the numbers of Fig. 8,
    simple cubic  v_21 = 6, v_41 = 24, v_51 = 0,   v_61 = 264,
    bcc           v_21 = 8, v_41 = 96, v_51 = 144, v_61 = 1876.
Models m052m0 to m052m6 are λ⁰ to λ¹² on the simple cubic lattice, m052m7 to m052m13 on bcc.
Counting six-step closed walks that visit no site twice gives v_61 = 1776 on bcc, not 1876. This
explains the seven mismatches, all at K⁶ on that lattice.

From GLC, the same function is ln Z(K, h) - hλ at the field h where λ = ∂(ln Z)/∂h.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two double series, where a[i, j] multiplies Kⁱ yʲ."""
    c = np.full(a.shape, Fraction(0))
    for i, j in zip(*np.nonzero(a)):
        c[i:, j:] += a[i, j] * b[:len(b)-i, :b.shape[1]-j]
    return c

calculated = {}
for lattice, first in [("sc", 0), ("bcc", 7)]:
    # ln_Z[m, j] is the coefficient of Kᵐ h²ʲ.
    ln_Z = np.array([[Fraction(c) for c in result[lattice][str(n)][:7]] for n in range(0, 13, 2)]).T

    # h/λ as a series in K and h², from λ/h = 1 - X and 1/(1-X) = 1 + X (1 + X (1 + ...)).
    X = -ln_Z[:, 1:] * [2, 4, 6, 8, 10, 12]
    X[0, 0] += 1
    h_over_lambda = np.full(X.shape, Fraction(0))
    h_over_lambda[0, 0] = Fraction(1)
    for _ in range(sum(X.shape)):
        h_over_lambda = times(X, h_over_lambda)
        h_over_lambda[0, 0] += 1

    # Lagrange inversion gives h(λ) = Σ_j c_j λ²ʲ⁺¹, with (2j+1) c_j the coefficient of h²ʲ in
    # (h/λ)²ʲ⁺¹. The λ derivative of ln Z - hλ is -h.
    G = np.full((7, 7), Fraction(0))
    G[:, 0] = ln_Z[:, 0]
    power = h_over_lambda
    for j in range(6):
        G[:, j+1] = -power[:, j] / ((2*j + 1) * (2*j + 2))
        power = times(times(power, h_over_lambda), h_over_lambda)

    for j in range(7):
        calculated[f"m052m{first + j}"] = G[:, j]

for row in reference:
    actual = calculated[row["model"]][int(row["power"])]
    residual = actual - Fraction(row["source"])
    row.update(actual=actual, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
