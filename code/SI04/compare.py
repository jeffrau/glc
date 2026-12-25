"""Compare with Pan, Phys. Rev. B 79, 134414 (2009), solid lines of Figs. 1 (bcc) and 2 (sc).

The model is lattice,λ. In each row x is D/J, and the source is kT_N/J read from the figure. The
tolerance is the drawing accuracy. The paper estimates T_N from the series χ/β = Σ a_n (βJ)ⁿ by
    kT_N/J = μ(n,m) = (n ν_n - m ν_m)/(n - m),  ν_n = a_n/a_{n-1},  Eq. (28),
and draws the average of μ(7,5) and μ(6,4). As a_n depends on x = βD, so does this average, and
D/J = x μ(x) gives the point on the curve.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.chebyshev import cheb2poly, chebfit

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def average(a):
    """The average of μ(7,5) and μ(6,4)."""
    ν = [None] + [a[n]/a[n-1] for n in range(1, 8)]
    return ((7*ν[7] - 5*ν[5])/2 + (6*ν[6] - 4*ν[4])/2) / 2

# μ at each x for the Ising curves.
ising = result["Ising"]
xs = np.array(ising["x"])
curves = {}
for name in ("sc", "bcc"):
    t = [t for t, _ in ising[name]]
    chi = np.array([increments for _, increments in ising[name]])
    μ = []
    for i, x in enumerate(xs):
        # D = 1, so β = x. For Jⁿ take clusters of up to n + 1 spins.
        # Degrees 11 and 12 give the same curves within 0.0001. A lower degree cuts the series
        # short, and a higher one fits the rounding errors of χ, about 10⁻¹⁰.
        a = []
        for n in range(8):
            fit = cheb2poly(chebfit(t, chi[:, :n + 1, i].sum(axis=1)/x, 12))
            a.append(fit[n] / (ising["J_max"]*x)**n)
        μ.append(average(a))
    curves[name] = np.array(μ)

for row in reference:
    D = float(row["x"])
    if D == 0:
        calculated = average(result["D = 0"][row["model"]])
    else:
        # A cubic through the four points nearest to D/J = x μ(x).
        μ = curves[row["model"].split(",")[0]]
        k = np.searchsorted(xs*μ, D)
        start = min(max(k - 2, 0), len(xs) - 4)
        near = slice(start, start + 4)
        calculated = Polynomial.fit((xs*μ)[near], μ[near], 3)(D)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
