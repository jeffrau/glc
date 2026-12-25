"""Compare with Domb and Wood, Proc. Phys. Soc. 86, 1 (1965), Tables 1 and 2.

With K = J/2kT and per site, Eqs. (21) and (25) are
    ln Z = ln 2 + Σ e_n Kⁿ/n!,   kTχ/m² = 1 + Σ j_n Kⁿ/n!,
with integers e_n (Table 1, "log_partition") and j_n (Table 2, "reduced_chi").

Three entries of Table 1 disagree. Each leaves out one term of the paper's own formula, and with
that term the formula gives GLC's value. For diamond, e_8 and e_9 lack 120960 p_8 and -2903040 p_8
of Eq. (23), with p_8 = 3 octagons per site. For fcc, e_8 lacks 5376 p_8t of Eq. (24). This graph
is a square with two more sites, one joined to each pair of opposite corners, and fcc has 78 per
site. Table V of Gonzalez et al., Phys. Rev. B 107, 235151 (2023), has GLC's value for fcc.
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
    run = result[row["model"]]
    if row["observable"] == "log_partition":
        calculated = factorial(n) * Fraction(run["ln Z"][n])
    else:
        # The moment is mσᶻ = 2mSᶻ, so χ is four times that of Sᶻ. It starts at order 1/kT.
        calculated = factorial(n) * 4*Fraction(run["chi"][n+1])
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
