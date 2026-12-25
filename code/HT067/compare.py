"""Compare with Wood and Dalton, J. Phys. C 5, 1675 (1972), b_5 and b_6 on pp. 1682 to 1684.

    kT χ/μ² = (X/3) (1 + Σ_r b_r Kʳ),  X = S(S+1),  Eq. (11).
The paper prints b_r as polynomials in η, X, the coordination number q and the numbers of closed
graphs. The reference is their value for the chain (q = 2) and the square lattice (q = 4, one
square per site). In the paper K and Eq. (11) also contain factors 1/S². The printed b_1 = 4qX/3
is right only without them, so K = J/2kT is used here.

Two errors in the print account for all mismatches.
b_6: in the term q X⁵ (2268000 + 6366240 η² + 1002240 η² + ...) the second η² should be η⁴.
b_5: the term (64/22325625) 882000 q(2q-1) X³(4X-3) η²(1-4η²) must be added to the print. An
isolated pair of spins, q = 1, can be solved exactly and needs the same correction.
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
    r = int(row["power"])
    # The result is χ in powers of β, and β = 2K.
    calculated = result[row["model"]][r+1] * 2**r / (S*(S+1)/3)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
