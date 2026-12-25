"""Compare with Honecker, Kaulke and Schotte, Eur. Phys. J. B 15, 423 (2000), Appendix A.

h_c1 and h_c2 are the fields at which one more spin flipped down or up costs no energy. (At large
Δ larger groups of spins flip first, and the plateau ends before that.) The paper gives both as
series in 1/Δ whose coefficients are ratios of polynomials in J and J'. The reference has their
values at J = -1 and J' = 1/6, 1/3, 1/2 and 1, where the name of the model ends with J'.
Everything is divided by |J|Δ, and "power" is the power of 1/Δ that is left. h_c1 of the tube,
Eq. (A.2), has no term in 1/Δ, which is power 2 here.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    n = int(row["power"])
    h = run["h"] if n == 0 else 0  # the field in the calculation, in order zero only
    # The energy of a flip is linear in the field: ε_down + (h_c1 - h) = 0, ε_up - (h_c2 - h) = 0.
    if row["observable"] == "h_c1":
        calculated = h - run["down"][n]
    else:
        calculated = h + run["up"][n]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
