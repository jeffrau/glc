"""Compare with Hamer, Oitmaa, Zheng and McKenzie, Phys. Rev. B 74, 060402(R) (2006).

The paper prints formulas. reference.csv has their coefficients of each power of λ.
  Chain, Eq. (18), at k = 0, π/2 and π (q0 to q2):
      S_1p^xx = (1 - λ²)^(1/4) / (4Λ),  S_1p^yy = (1 - λ²)^(1/4) Λ / 4,  Λ² = 1 + λ² - 2λ cos k.
  Square lattice, Eqs. (20) and (21), at (0, 0), (π/2, 0), (π/2, π/2), (π, π/2) and (π, π)
  (q0 to q4): E(k) through λ⁴ and S_1p^xx through λ³.
The calculation has the coupling along z, so the paper's xx is called "Sz weight" and its yy
"Sy weight". GLC gives the same quantities with no further factor.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    lattice = result["chain" if row["model"] == "tfim_chain_probe" else "square"]
    quantity, q = row["observable"].rsplit(" q", 1)
    calculated = lattice[quantity][int(q)][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
