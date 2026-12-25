"""Compare with Noculak et al., Phys. Rev. B 107, 214414 (2023), Appendix C.

    χ(T1⊥) = (N_⊠/2ᴺ) [β + (β²/3)(J + 2D)] + O(β³)  and  χ(ψ3) = χ(T1⊥),
with N_⊠ tetrahedra. The Weiss temperature Θ, the ratio of the two coefficients, does not depend
on the normalization of the field. It is theta in reference.csv. The θ of the paper is an angle,
J = cos θ and D = sin θ. For the first coefficient the reference is 1/4 per spin, the value
S(S+1)/3 for a unit vector on each site.

GLC gives Θ = (J - 2D)/2 in place of (J + 2D)/3. Two steps in the paper explain this. Eq. (C2)
has a factor 1/3 where the three orders of the product (J + D)MM give 3/3! = 1/2. And both
patterns have the energy -J + 2D in Eqs. (B2) and (B5), so Θ should contain J - 2D.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

exchange = {"Heisenberg": (1, 0), "indirect_DM": (0, -1), "mixed": (1, -1)}  # J and D
runs = {(run["J"], run["D"]): run for run in result}

for row in reference:
    run = runs[exchange[row["model"]]]
    T1, psi3 = run["T1"], run["psi3"]
    if row["observable"] == "curie":
        calculated = T1[1]
    elif row["observable"] == "theta":
        calculated = T1[2]/T1[1]
    else:
        calculated = psi3[2] - T1[2]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
