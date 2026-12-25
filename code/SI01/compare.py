"""Compare with Wentworth and Wang, Phys. Rev. B 36, 8687 (1987).

fcc, R^k          coefficient of Rᵏ (βJ)ⁿ in χ/β at D = h = 0, Eq. (44).
fcc_x_y_R         coefficient of (βJ)ⁿ at fixed x = βD, y = β(h + 24JM) and R:
  finite          χ/β, Eqs. (42) and (A2)
  momentR         magnetization, Eqs. (40) and (A1)
  heat            specific heat per spin over k_B, Eqs. (43) and (A3)
For the last three the paper prints polynomials in p, q, R and 1/x, with hundreds of
coefficients in Table VI. reference.csv holds their values at these x, y and R.

Four rows disagree.
  R³ at n = 3, R² at n = 5   Eq. (44) cuts these two numbers off instead of rounding them.
  finite, n = 5 and 6        Table VI is incomplete. Differentiating its magnetization by Eqs. (41-42)
                             gives twelve terms that the columns c⁵ and c⁶ lack, all with j = 2, and
                             -22045072/5 for the printed c⁶₅₅₀ = -2204502/5. This shifts the two rows
                             by +52369.87 and -2505689, which accounts for both residuals within the
                             accuracy of the fit.
"""
import csv
import json
from math import cosh, exp, sinh
import numpy as np
from numpy.polynomial.chebyshev import cheb2poly, chebfit

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# D = 0: at each power of βJ solve for the polynomial in R.
R = [R for R, _ in result["D = 0"]]
chi = np.array([coefficients for _, coefficients in result["D = 0"]])
a = np.linalg.solve(np.vander(R, increasing=True), chi)
for k in range(7):
    series["fcc", f"R^{k}"] = a[k]

def powers(t, values, u_max, degree):
    """Coefficients of u, u², ... in a polynomial fitted at the points u = t u_max."""
    # The constant term is not needed. Taking out one value leaves more digits for the rest.
    c = cheb2poly(chebfit(t, values - values[0], degree))
    return c / u_max**np.arange(len(c))

# χ/β at fixed x. For uⁿ take clusters of up to n + 1 spins. Degree ten describes χ down to its
# rounding errors. A higher degree would fit these errors too.
t = [t for t, _ in result["six spins"]["samples"]]
sums = np.array([v for _, v in result["six spins"]["samples"]])
a = [powers(t, sums[:, min(n, 5)], result["six spins"]["u_max"], 10)[n] for n in range(7)]
t, seven = np.array(result["seven spins"]["samples"]).T
# Seven spins add to u⁶ only.
a[6] += powers(t, seven, result["seven spins"]["u_max"], 10)[6]
series["fcc_1.5_0_0.75", "finite"] = a

for run in result["field"]:
    x, y, R = run["x"], run["y"], run["R"]
    t, values = np.array(run["samples"]).T
    a = powers(t, values, run["u_max"], len(t) - 1)
    if y:
        # The calculation has M = p in the field y - 24uM. The next term of M is a₂u², which changes
        # the field by -24a₂u³. The susceptibility at u = 0 is q - p², so M changes by that factor
        # times the change of the field.
        p = 2*sinh(y) / (exp(-x) + 2*cosh(y))
        q = 2*cosh(y) / (exp(-x) + 2*cosh(y))
        a[3] -= 24*(q - p*p)*a[2]
    series[f"fcc_{x}_{y:.1f}_{R}", "momentR" if y else "heat"] = a

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
