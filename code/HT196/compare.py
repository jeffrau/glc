"""Compare with Butera and Pernici, Physica A 507, 22 (2018), Eqs. (13) and (14) and Tables 7 and 8.

Coefficients of log Z per site. The first word of "model" in reference.csv says which ones:
    zero            of Kⁿ at D = h = 0, Table 8
    field j         of Kⁿ in the jth derivative with respect to h, at D = h = 0, Table 8
    physical Δ H    of Kⁿ at fixed Δ and H, with D = KΔ and h = KH inserted in Table 8 (J = 1)
    fixed A B       g_n of Table 8 at fixed A and B
    low q S u x     L_n of Table 7, or of Eqs. (13) and (14), at fixed u and x
The paper prints polynomials. reference.csv has their values at these points, exact for the
first two and in floating point for the others. The caption of Table 7 has μ = exp(h). Here
μ = exp(-h/S) as in Eq. (5).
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

    elif kind == "low":
        # The variance is Σ n² L_n μⁿ. Clusters of j sites start at μʲ, so their part is fitted
        # to μʲ times a polynomial. The weights w make this a least-squares fit to the part itself.
        mu = np.array(series["mu"])
        parts = np.diff(series["variance"], prepend=0).T
        total = np.zeros(len(parts) + 1)
        for j, part in enumerate(parts, 1):
            fit = Chebyshev.fit(mu, part/mu**j, len(mu)-1-j, w=mu**j).convert(kind=Polynomial).coef
            total[j:] += fit[:len(total)-j]
        coefficients[model] = [None] + [float(total[n]/n**2) for n in range(1, len(total))]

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
