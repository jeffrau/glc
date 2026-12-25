"""Compare with Wood and Rushbrooke, Proc. Phys. Soc. A 70, 765 (1957), table on p. 767.

With θ = kT/J and χ in units of N g²β²/J, the table lists a_n for S = 1 in
    χθ = S(S+1)/3 Σ_n a_n/θⁿ,  a_0 = 1.
The fractions are exact. The tolerance covers the rounding of GLC's floating-point numbers.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    # χ starts at order 1/θ, with coefficient S(S+1)/3 = 2/3.
    calculated = result[row["model"]][int(row["power"]) + 1] / (2/3)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
