"""Set beside Sushkov, Oitmaa and Zheng, Phys. Rev. B 66, 054401 (2002), Figs. 1 to 3.

The figures show 1/χ at λ = 1 for the three fields, extrapolated from seventh-order series. The
paper does not say how, so nothing is graded here. Two choices are inferred from the figures:
    normalization   χ = -∂²E/∂f² per spin. Eq. (6) has +½ ∂²E/∂f².
    extrapolation   the Padé approximants below, [numerator/denominator]
In the reference, x is g = J2/J1. "resolution" is half the error bar in Fig. 1, and half the
size of the marker and its line in Figs. 2 and 3. The column "alternate" has the result with
the degrees of numerator and denominator interchanged.

The plaquette point does not agree. The four approximants that use all of the seventh-order series
for Eq. (9) give 1/χ between 159 and 228 at g = 0.1, and Fig. 3 has 13.
"""
import csv
import json
import glc
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def response(energy, t):
    """χ through order seven from the energies E(λ, t) at field f = λt.

    A translation reverses the field, so E is even in t. At order n in λ it has degree n at
    most. Through order nine this leaves five powers of t², fitted to six values of t.
    """
    u = (np.array(t)/max(t))**2
    fit = np.polynomial.polynomial.polyfit(u, energy, 4)
    return -2*fit[1, 2:]/max(t)**2

chi = {("longitudinal", float(g)): series for g, series in result["longitudinal"].items()}
for name in ("transverse", "plaquette"):
    chi[name, 0.1] = response(result[name]["energy"], result[name]["t"])

# The first power of λ in χ, and the approximant for the remaining series.
choice = {"longitudinal": (2, [2, 3]), "transverse": (0, [4, 3]), "plaquette": (4, [1, 2])}

for row in reference:
    first, (m, n) = choice[row["model"]]
    series = glc.Series(chi[row["model"], float(row["x"])][first:])
    calculated = 1/series.pade(m, n).evaluate(1)
    row.update(actual=calculated, residual=calculated - float(row["source"]), status="ungraded",
               alternate=1/series.pade(n, m).evaluate(1))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
inside = sum(abs(row["residual"]) <= float(row["resolution"]) for row in reference)
print(inside, "of", len(reference), "within the error bar or marker. None is graded.")
