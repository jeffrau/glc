"""Compare with Brown, Phys. Rev. 104, 624 (1956), p. 624.

With t = kT/J and per atom,
    χ = g²β² S(S+1)/3kT Σ_n a_n/tⁿ,  a_0 = 1.
The paper gives a_5 as a polynomial in S(S+1) for each lattice. reference.csv holds its values
at the six spins of Table I. The model "bcc,1.5" is the bcc lattice with S = 3/2.
These are exact fractions. The tolerance covers the rounding of GLC's floating-point numbers.

Wood and Rushbrooke, Proc. Phys. Soc. A 70, 765 (1957), p. 767, found another a_5. It differs from
Brown's by -(8/1215) z p_2 X³(4X - 3), with X = S(S+1), z neighbours and p_2 squares on each bond.
This vanishes for S = 1/2, where Brown and GLC agree.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

z = {"square": 4, "sc": 6, "bcc": 8}
p2 = {"square": 2, "sc": 4, "bcc": 12}
left = []  # relative difference from the later a_5
for row in reference:
    lattice, S = row["model"].split(",")
    X = Fraction(S)*(Fraction(S) + 1)
    # The susceptibility of Sᶻ starts at order 1/t, with coefficient S(S+1)/3.
    calculated = result[row["model"]][int(row["power"]) + 1] / float(X/3)
    published = Fraction(row["source"])
    residual = calculated - float(published)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    later = published - Fraction(8, 1215) * z[lattice]*p2[lattice] * X**3 * (4*X - 3)
    left.append(abs(calculated/float(later) - 1))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print(f"largest relative difference from Wood and Rushbrooke's a_5: {max(left):.0e}")
