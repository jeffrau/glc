"""Compare with Morita, J. Math. Phys. 12, 2062 (1971), Tables IV-VI.

The tables print the coefficients of the moments in powers of the longitudinal exchange,
    σ⁽²ⁿ⁾(R) = Σ_l J∥²ˡ J⊥²ⁿ⁻²ˡ σ_2l⁽²ⁿ⁾(R)       ("J0", "J2", ...),
and their sum, the moment for J∥ = J⊥ = 1 ("total"). The coefficients come from a fit to the
five values of J∥ in result.json. The model "sc,210" is R = (2, 1, 0) on the simple cubic lattice.

Table VI has 17.5 for σ_2⁽⁸⁾ at (4, 0, 0). GLC gives zero, and so does the paper's own sum rule
Σ_R σ_2⁽⁸⁾(R) = 0, Eq. (2.14), with the other entries of the column. The printed σ_0⁽⁸⁾ = 17.5
is already the whole total. The entry looks like a misprint that repeats its neighbour.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

sigma = {}  # (lattice, R) -> {J∥: moments}
for lattice, runs in result.items():
    for run in runs:
        for entry in run["moments"]:
            R = "".join(map(str, entry["R"])).ljust(3, "0")
            sigma.setdefault((lattice, R), {})[run["J_parallel"]] = entry["sigma"]

for row in reference:
    order = int(row["power"])
    values = {J: s[order] for J, s in sigma[tuple(row["model"].split(","))].items()}
    if row["observable"] == "total":
        calculated = values[1]
    else:
        # σ is a polynomial in J∥². The power J∥²ⁿ is absent, because Sᶻ is conserved for J⊥ = 0.
        fit = np.polynomial.polynomial.polyfit(
            np.square(list(values)), list(values.values()), order//2 - 1)
        # Correlations of 2Sᶻ have integer coefficients. So the coefficients are multiples of 1/4.
        power = int(row["observable"].removeprefix("J"))
        calculated = round(4*fit[power//2]) / 4
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
