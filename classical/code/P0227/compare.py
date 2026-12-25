"""Compare with Ohno, Okabe and Morita, Prog. Theor. Phys. 71, 714 (1984), Appendix 2(i).

The paper gives the bulk susceptibility χ = Σ_l a_l Kˡ for any n, for example
    a₅ = 3543 + 522 Q₁ + 6 Q₂,
where the Q_i and T_i of Appendix 1 are rational functions of n. reference.csv has the values
of a_0 to a_10 at n = 1 to 10 that follow from these formulas. The model "scn4" is n = 4.

Eqs. (2.3a) and (2.4) define χ = Σ_g <σ_f·σ_g>, which starts at n for spins of length √n.
The printed series starts at a₀ = 1, so it is taken to be divided by n.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = row["model"].removeprefix("scn")
    # Σ <σ_f·σ_g>/n = Σ <s_f·s_g> for unit spins s, which is n times the sum for one component.
    calculated = int(n) * Fraction(result[n][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
