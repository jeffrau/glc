"""Compare with Wentworth, Wang and Westwanski, J. Phys. C 20, 6255 (1987).

Models are lattice_x_y with x = βD and y = β(h + 2zJM). Each row is the coefficient of (βJ)ⁿ.
  moment      magnetization M, Eq. (24) and Tables 1-3
  response    χ/β at y = 0, Eq. (26) and Table 4
The tables list the coefficients of polynomials in p = <Sᶻ>, q = <(Sᶻ)²> of a single spin and
1/x. reference.csv holds the values of these polynomials at the given x and y.

The six fourth-order rows of χ/β disagree. Table 4 has a coefficient 41 for q/x in the group
proportional to z. With 4 in its place all six agree, and the coefficient stays finite as x → 0,
as it must. The 41 is probably a misprint. reference.csv keeps it.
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
for run in result:
    z, x, y = run["z"], run["x"], run["y"]
    p = 2*sinh(y) / (exp(-x) + 2*cosh(y))
    q = 2*cosh(y) / (exp(-x) + 2*cosh(y))
    t, values = np.array(run["samples"]).T

    # The polynomial through all points, in powers of u = t u_max. Its value at u = 0 is known.
    start = p if y else q
    a = cheb2poly(chebfit(t, values - start, len(t) - 1)) / run["u_max"]**np.arange(len(t))
    if y:
        # The calculation has the field y - 2zup in place of y - 2zuM. With M = p + m₂u² + m₃u³
        # the field is off by -2z(m₂u³ + m₃u⁴). The response of M to a field is v + 2zv²u, v = q - p².
        # Collecting powers gives m₃ = a₃ - 2zv a₂ and m₄ = a₄ - 2zv a₃.
        v = q - p*p
        a[4] -= 2*z*v*a[3]
        a[3] -= 2*z*v*a[2]
    series[f"{run['lattice']}_{x}_{y}"] = a

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
