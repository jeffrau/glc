"""Compare with Morita, Kobayashi, Katsura and Abe, Phys. Lett. A 32, 367 (1970).

Eq. (3), for any of the lattices, and Eq. (4), for the chain, give
    <Sᶻ_0(0) Sᶻ_0(t)> = 1/4 - (t²/2!) M_2 + (t⁴/4!) M_4 - (t⁶/6!) M_6 + ...,
where M_n is a polynomial in J⊥ and J∥. M_n is the moment with n commutators, as in
result.json. reference.csv holds the paper's polynomials evaluated at J⊥ = 1 and the
J∥ in the model name.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"])//2]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
