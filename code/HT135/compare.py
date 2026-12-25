"""Compare with Dalton and Rimmer, Phys. Lett. 29A, 611 (1969), b1 to b4 on p. 612.

The coefficients b_n are polynomials in X = S(S + 1), η, the coordination number q and the
numbers p3 and p4 of triangles and squares per site. The first is b1 = 4qX/3. reference.csv
has their values for
    line    q = 2, p3 = 0, p4 = 0
    square  q = 4, p3 = 0, p4 = 1
    tri     q = 6, p3 = 2, p4 = 3
A model is named "lattice,S,η" and the power is n.

The letter does not define the expansion variable. Its sequel, J. Phys. C 4, L4 (1971), refers
to these b_n and defines it in Eq. (1), for spins of unit length. For J = 1 and spins of length S,
    χ = β (X/3) (1 + Σ b_n Kⁿ),  K = β/2.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    chi = result[row["model"]]
    S = float(row["model"].split(",")[1])
    n = int(row["power"])
    calculated = chi[n+1] / (S*(S + 1)/3) * 2**n
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
