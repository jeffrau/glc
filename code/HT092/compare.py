"""Compare with Brown and Luttinger, Phys. Rev. 100, 685 (1955), Eqs. (5) and (8)-(11).

With t = kT/J and per atom, Eq. (5) is
    χ = g²β² S(S+1)/3kT Σ_n a_n/tⁿ,  a_0 = 1.
The paper gives a_1 to a_4 as polynomials in S(S+1) for each lattice. reference.csv holds their
values at the six spins of Table I. The model "bcc,1.5" is the bcc lattice with S = 3/2.
These are exact fractions. The tolerance covers the rounding of GLC's floating-point numbers.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    S = float(row["model"].split(",")[1])
    # The susceptibility of Sᶻ starts at order 1/t, with coefficient S(S+1)/3.
    calculated = result[row["model"]][int(row["power"]) + 1] / (S*(S+1)/3)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
