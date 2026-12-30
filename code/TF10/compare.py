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

def coefficient(grid, n, degree):
    # Average opposite exchanges for even powers and take half the difference for odd powers.
    x, a = np.array(grid["J"]), np.array(grid["increments"])
    x = (x-x[::-1])/2
    a = (a+(-1)**n*a[::-1])/2
    u = x/max(abs(x))
    powers = np.polynomial.polynomial.polyvander(u, degree)
    value = np.zeros(len(result["beta"]))
    # One spin gives a constant. The j+1 site increment starts at J^j.
    for j in range(1, n+1):
        terms = np.arange(j+(n-j)%2, degree+1, 2)
        fit = np.linalg.lstsq(powers[:, terms], a[:, j]/2, rcond=None)[0]
        value += fit[list(terms).index(n)]/max(abs(x))**n
    return value

wide, narrow = result["grids"]
for power in (6, 7):
    value = coefficient(wide, power, 14)
    checks = [coefficient(wide, power, degree) for degree in (12, 16)]
    checks.append(coefficient(narrow, power, 14))
    spread = np.max(np.abs(checks-value), axis=0)
    print("Power", power, "half susceptibility", value, "largest change", spread)
    for b, c in zip(result["beta"], value):
        series[f"fcc{b}"][power] = 2*c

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
        if n >= 6:
            # The large signed integers cancel. Use the 64-digit evaluation in the CSV
            # for the subtraction after checking it against the direct exponential sum.
            assert abs(published - float(row["source"])) < 1e-5
            published = float(row["source"])
    residual = calculated - published
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
