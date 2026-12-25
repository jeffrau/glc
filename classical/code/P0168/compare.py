"""Compare with Horwitz and Callen, Phys. Rev. 124, 1757 (1961), Eqs. (70), (74) and (81).

The paper gives ln Z through third order in the exchange, as sums over the lattice multiplied by
the cumulants M_n of one spin in a field. With S = ±1, h = gμ₀H/kT and the paper's S̄ = 0,
    M_1 = tanh h,  M_2 = 1 - M_1²,  M_3 = -2 M_1 M_2.
On the triangular lattice each spin has 6 neighbours and Σ_jk J_ij J_jk J_ki = 12 J_ij³, so
    (1/N) ln Z = ln(2 cosh h) + 3 M_1² K + (3/2 M_2² + 18 M_2 M_1²) K²
                 + (M_3²/2 + 18 M_3 M_2 M_1 + 2 M_2³ + 36 M_3 M_1³ + 108 M_2² M_1²) K³.
reference.csv holds this at h = 0 (pressure) and its second (chi) and fourth (four) derivatives.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {("tri", "pressure"): result["ln Z"], ("tri", "chi"): result["second derivative"],
          ("tri", "four"): result["fourth derivative"]}

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
