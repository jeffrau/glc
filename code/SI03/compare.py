"""Compare with Wentworth and Wang, J. Phys.: Condens. Matter 1, 3349 (1989), Table 2.

The table lists C/k_B = g₀ + (βJ)² [L/M] at D/2zJ = 0.1, Eqs. (32)-(34). Here [L/M] is the Padé
approximant to g₂ + g₃ βJ + g₄ (βJ)² + ... with L powers in the numerator. The model is
100 kT/2zJ and the observable is L/M.

In reproduce.py the exchange is multiplied by λ, so the coefficient of λⁿ is gₙ (βJ)ⁿ and the
approximant is evaluated at λ = 1.

One entry disagrees, 0.1555 for [2/2] at kT/2zJ = 0.82. The calculated 0.1558 fits the trend of
the neighbouring temperatures better, so the table probably has a misprint.
"""
import csv
import json
import numpy as np
from numpy.polynomial.chebyshev import cheb2poly, chebfit
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

t = [t for t, _ in result["samples"]]
C = np.array([values for _, values in result["samples"]])
series = {}
for i, T in enumerate(result["T"]):
    # The polynomial through all points, in powers of λ = t λ_max. Its value at λ = 0 is known.
    g0 = result["one spin"][i]
    a = cheb2poly(chebfit(t, C[:, i] - g0, len(t) - 1)) / result["λ_max"]**np.arange(len(t))
    series[f"{100*T:.0f}"] = g0, a

for row in reference:
    g0, a = series[row["model"]]
    L, M = map(int, row["observable"].split("/"))
    calculated = g0 + glc.pade(list(a[2:L + M + 3]), L, M).evaluate(1)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
