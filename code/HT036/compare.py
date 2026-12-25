"""Compare with Tsuboi and Shiroishi, J. Phys. A 38, L363 (2005), Table I.

The table lists the coefficients p_k(3) at zero field in  P(3) = Σ_k p_k(3) (J/T)ᵏ.
Both sides are exact fractions and have to be equal.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# P(3) = 1/8 + <Sᶻ_1 Sᶻ_2> + <Sᶻ_1 Sᶻ_3>/2, and the energy per spin is 3 <Sᶻ_1 Sᶻ_2>.
# result.json has series in 4J/T, so the coefficient of (J/T)ᵏ gets a factor 4ᵏ.
P3 = [4**k * (Fraction(energy)/3 + Fraction(c13)/2)
      for k, (energy, c13) in enumerate(zip(result["energy"], result["S1 S3"]))]
P3[0] += Fraction(1, 8)

for row in reference:
    calculated = P3[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
