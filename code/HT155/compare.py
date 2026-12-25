"""Compare with Stephenson, Pirnie, Wood and Eve, Phys. Lett. A 27, 2 (1968), table on p. 3.

With θ = kT/J, X = S(S+1) and z neighbours per site, the paper writes
    χ̄ θ = (X/3) Σ a_n/θⁿ,  C/(Nk) = (2/3) z X²/θ² Σ C_n/θⁿ,
and prints a_7 and C_6 as polynomials in X. χ̄ is the susceptibility of Sᶻ per spin. The letter
has "1/3 ×" in place of X/3, a misprint. It follows Rushbrooke and Wood, Mol. Phys. 1, 257 (1958),
who have S(S+1)/3 in their Eq. (4).
reference.csv holds the polynomials evaluated at S = 1/2 and 1. The tolerance adds up half
a unit in the last printed digit of every term, and the values are rounded two digits beyond it.

Both bcc values of a_7 miss by 1.0110 X⁷. The coefficient of X⁷ is printed as 4.2334144814×10⁴.
The limit of large S gives 4.2335155814×10⁴, which removes the difference. The other nine
disagreements are below 2 parts in 10⁸ and come from the last printed digits.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

neighbours = {"fcc": 12, "bcc": 8, "sc": 6, "tri": 6, "square": 4}

for row in reference:
    lattice, spin = row["model"].split(",")
    X = Fraction(spin)*(Fraction(spin) + 1)
    series = result[row["model"]]
    if row["observable"] == "a":
        calculated = 3*Fraction(series["chi"][8])/X  # a_7/θ⁷ in χ̄θ is β⁸ in χ
    else:
        calculated = Fraction(series["C"][8])/(Fraction(2, 3)*neighbours[lattice]*X**2)

    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
