"""Compare with Butera and Pernici, Physica A 507, 22 (2018), Table 8.

Coefficients of log Z per site. The first word of "model" in reference.csv says which ones:
    zero            of Kⁿ at D = h = 0, Table 8
    field j         of Kⁿ in the jth derivative with respect to h, at D = h = 0, Table 8
    physical Δ H    of Kⁿ at fixed Δ and H, with D = KΔ and h = KH inserted in Table 8 (J = 1)
    fixed A B       g_n of Table 8 at fixed A and B
The paper prints polynomials. reference.csv has their values at these points, exact for the
first two and in floating point for the others.
"""
import csv
import json
from fractions import Fraction
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

coefficients = {}
for model, series in result.items():
    kind = model.split()[0]
    if kind in ("zero", "field"):
        coefficients[model] = [Fraction(c) for c in series]
    elif kind == "physical":
        coefficients[model] = series

    elif kind == "fixed":
        # The variance is Σ n(n-1) g_n Kⁿ⁻².
        K = series["K"]
        fit = Chebyshev.fit(K, series["variance"], len(K)-1).convert(kind=Polynomial).coef
        coefficients[model] = [None, None] + [float(fit[n-2]/(n*(n - 1))) for n in range(2, 8)]

for row in reference:
    calculated = coefficients[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
