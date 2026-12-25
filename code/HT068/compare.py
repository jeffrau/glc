"""Compare with Jou and Chen, J. Phys. C 6, 2713 (1973), b_6 and b_7 on p. 2716.

    χ = (C/T) [1 + Σ_n b_n(η) (J/2kT)ⁿ/n!],  C = g²μ²/4k per site,  Eq. (5).
The paper prints b_n as polynomials in η, the coordination number and the numbers of closed
graphs. The reference is their value for the chain at η = 0, 1/6, ..., 1, labelled 0 to 6.

b_7 agrees only at η = 1. It agrees at all seven values if -99 in the term
-224 q σ³ (149 η⁶ + 339 η⁴ - 99), σ = q - 1, is -99 η². The Ising chain, η = 0, has b_7 = 2⁷.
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
    n = int(row["power"])
    # χ/β starts at 1/4. A power βⁿ is 2ⁿ powers of J/2kT.
    calculated = float(4 * Fraction(result[row["model"]][n+1]) * 2**n * factorial(n))
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
