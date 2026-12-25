"""Compare with Wu, Katsura, Li, Cai and Guan, Phys. Rev. B 105, 064419 (2022), Eq. (37).

The energy of three magnons on one site, above the polarized state, is
    E₃(k) = 6 S Jz + D (6S - 9) + 3S(S-1) Jxy²/(Jz - 2D)
            - 3S(S-1)(2S-1) Jxy³ cos k / [2 (Jz - 2D)²]
            + 3S(S-1) Jxy⁴/[4 (Jz - 2D)²] · [2S(2S-1)/(Jz - 3D) - S²/(2D) - (2S² - 2S - 1)/(Jz - 2D)].
reference.csv holds this formula at Jz = 1 for four pairs of S and D, by powers of Jxy. S = 2 with
D = 1 and D = 1.5 are the cases of Fig. 7(c) and (f). "hop" is the coefficient of cos k and "center"
is the rest.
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
    if row["observable"] == "center":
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
