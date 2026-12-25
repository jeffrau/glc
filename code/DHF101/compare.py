"""Compare with Hida, J. Phys. Soc. Jpn. 67, 1540 (1998), Fig. 3.

The figure shows the triplet gaps Δ_N at (π,π) and Δ_C at (π,0) against β = J3/J1, for
α = J2/J1 = 0.3 to 0.7. N0.3 is Δ_N at α = 0.3. The gaps follow from the series in z = 1/β
through the [3,3] Padé approximant of Δ^(-1/ν), Eq. (3.6), with ν = 0.71:
    Δ = ([3,3] of Δ^(-1/ν))^(-ν).
The paper does not state the unit of Δ. It is J3, because the curves tend to 1 at large β.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

nu = 0.71  # three-dimensional classical Heisenberg model, Ref. 33 of the paper
pade = {Q + alpha: glc.Series(series[Q]).power(-1/nu).pade(3, 3)
        for alpha, series in result.items() for Q in "NC"}

for row in reference:
    beta = float(row["x"])
    calculated = pade[row["model"]].evaluate(1/beta)**(-nu)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
