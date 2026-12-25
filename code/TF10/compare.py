"""Compare with Yanase, Takeshige and Suzuki, J. Phys. Soc. Jpn. 41, 1108 (1976), Table II.

The table has the integers P_jm and D in the susceptibility coefficients, Eqs. (26) and (27),
    χ_n(b) = [2 cosh(b/2)]^-(n+1) Σ_jm (P_jm/D) bʲ exp(m b),  b = βΔ,
for m = (n+1)/2, (n-1)/2, ... ≥ 0. Negative m follow from P_j,-m = (-1)^(n+j+1) P_jm.
  fcc   zero temperature. Only m = (n+1)/2 and j = 0 remain, and χ_n is P/D.
  fcc1  the whole sum at b = 1. It tests one combination of the integers for each n.
  fcc2, fcc4 and fcc6 are the same at b = 2, 4 and 6.
In reference.csv, P has one list for each j, with m in descending order.
"""
import csv
import json
from fractions import Fraction
from math import cosh, exp
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# With Δ = 1 the coefficient of Jⁿ in χ is 2χ_n.
series = {"fcc": result["ground state"]}
for beta, chi in zip(result["beta"], np.transpose(result["chi"])):
    # The polynomial through all the points. Its powers up to J⁵ are used.
    fit = Chebyshev.fit(result["J"], chi, len(chi) - 1)
    series[f"fcc{beta}"] = fit.convert(kind=Polynomial).coef

for row in reference:
    model, n = row["model"], int(row["power"])
    calculated = series[model][n] / 2
    if model == "fcc":
        published = float(Fraction(row["source"]))
    else:
        # The sum over the printed integers, which is also the value in `source`.
        b, published = int(model[3:]), 0
        for j, integers in enumerate(json.loads(row["P"])):
            for i, P in enumerate(integers):
                m = (n + 1)/2 - i
                published += P * b**j * exp(m*b)
                if m > 0:
                    published += (-1)**(n + j + 1) * P * b**j * exp(-m*b)
        published /= int(row["D"]) * (2*cosh(b/2))**(n + 1)
    residual = calculated - published
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
