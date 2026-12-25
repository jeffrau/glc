"""Compare with Durczewski, J. Phys. C 6, L413 (1973), Eqs. (4) to (8).

    C/k_B = β² Σ_n c_n βⁿ  and  χ = (X/3) β Σ_n a_n βⁿ,  X = s(s+1), per site.
The paper prints c_n, a_nˣˣ and a_nᶻᶻ as polynomials in X, k and h. The reference is their value
at each s, k and h of the calculation, labelled s,k,h.

All mismatches are in c_2 and in a_3 along x. The calculation gives different polynomials.
c_2: every term with h is 8 times larger and 2X-3 is 20X-3. This also follows from the printed
a_2ˣˣ, because ∂²c_2/∂h² = 16X a_2ˣˣ. The terms (8/75) X² (134X²-56X+1) (4k³+k⁴) are missing.
At s = 1/2 they give 33k⁴/16, as the Ising model does for large k.
a_3ˣˣ: the last two terms in the bracket are -(116X²+56X-33/8) k² - 180(2X+1) h². A term k h² has
one bond, and free spins polarized along x do not feel k at first order.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    s = float(row["model"].split(",")[0])
    n = int(row["power"])
    if row["observable"] == "heat":
        calculated = run["C"][n+2]
    else:  # x or z
        calculated = run[row["observable"]][n+1] / (s*(s+1)/3)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
