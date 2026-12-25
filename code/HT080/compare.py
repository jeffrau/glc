"""Compare with Kuz'min, Kuzian and Richter, Eur. Phys. J. Plus 135, 750 (2020), Tables 1 and 2.

The tables list the integers a_n in the susceptibility, Eq. (2),
    χ = (N g² μ_B² S(S + 1)/3kT) Σ_n a_n xⁿ/((2S + 1)ⁿ n!),  x = J/kT.
The model name in reference.csv is the spin S.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    S = Fraction(row["model"])
    n = int(row["power"])
    # With g μ_B = 1 and J = 1, χ per site has xⁿ/kT at β^(n+1).
    chi = Fraction(result[row["model"]][n+1])
    calculated = chi * 3 * (2*S + 1)**n * factorial(n) / (S*(S + 1))
    if S > 1/2:
        calculated = float(calculated)  # GLC works in floating point for these spins.
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
