"""Compare with Krupnitska, Phys. Rev. B 102, 064403 (2020), Eq. (2.17), for the octahedral chain.

The effective model has a pseudospin 1/2 on each square, up if the square is polarized and down
if it has one magnon,
    H_eff = Σ_m [C - h_eff Tᶻ_m - J_eff (Tˣ_m Tˣ_{m+1} + Tʸ_m Tʸ_{m+1})],
    h_eff = h - h1 - (J1 - J3 + J4 - J5)²/(8 J2),   J_eff = (J1 - J3 + J4 - J5)²/(16 J2).
One magnon then has the energy h_eff - J_eff cos k. "mean" is h_eff and "cos" is -J_eff, by powers
of the connecting couplings, at J2 = 1 and h = 4. The paper does not define h1 for this chain. The
fields in its figures, 0.98 h1 = 8.82 at J2 = 4 and J = 1, give h1 = 2 J2 + J, where J is the mean
of J1, J3, J4 and J5.

The paper keeps only excited states with a flipped spin on a site (m,5). They lower h_eff by
(J1 - J3 + J4 - J5)²/(16 J2). The uniform state of the same square adds half of that, which makes
3/32 in place of the printed 1/8.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    power = int(row["power"])
    if row["observable"] == "mean":
        calculated = result[row["model"]]["stay"][power]
    else:
        calculated = 2*result[row["model"]]["move"][power]  # moves to the left and to the right
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
