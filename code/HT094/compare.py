"""Compare with Domb and Sykes, Proc. Phys. Soc. B 69, 486 (1956).

The letter gives a_6 for six lattices. Per spin, in units of g²μ_B²,
    χ = (1/4kT) [1 + Σ a_n (J/kT)ⁿ].
The letter does not write down H or this series. They are those of Rushbrooke and Wood, whose
work it extends, as in Mol. Phys. 6, 409 (1963), Eqs. (1) and (3).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    chi = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    # χ starts at 1/kT, so a_n belongs to the power n + 1.
    calculated = 4*Fraction(chi[row["model"]][n+1])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
