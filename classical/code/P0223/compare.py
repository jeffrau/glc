"""Compare with Birecki, Stanley and Shapira, Phys. Rev. B 8, 2327 (1973), Appendix B.

The paper computes, for unit spins s_i on the fcc lattice,
    σ = <sᶻ_i>              the magnetization, Eq. (3.1), "mag" in reference.csv,
    η = <s_i·s_{i+δ}>       the nearest-neighbour correlation, Eq. (3.2), "bond",
through K³ in the exchange and to all orders in the field z. It prints no numbers for these
series, only formulas for each graph as functions of z (Appendix B) and counts (Table I).

reference.csv holds those formulas combined with Eq. (2.23) and expanded in z. The model
"ze4" with power 3 is the coefficient of z⁴ K³. The counts are those of Table I.

Some of these counts are wrong, and the terms that use them disagree beyond the lowest power
of z. Counting on the lattice gives 117 for graph 2.7*, where the table has 234, which changes
the K² terms of η. It gives 132 for graph 3.2**, where the table has 66, which changes the K³
terms of σ. The K³ terms of η use five more wrong counts and one wrong factor, for graph 3.8*.
With the correct numbers every term agrees with GLC.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# log_Z[j][k] is the coefficient of zʲ Kᵏ in log Z per site.
log_Z = {int(j): [Fraction(c)/factorial(int(j)) for c in series] for j, series in result.items()}

for row in reference:
    j, k = int(row["model"].removeprefix("ze")), int(row["power"])
    if row["observable"] == "mag":
        calculated = (j+1) * log_Z[j+1][k]    # σ = ∂(log Z)/∂z
    else:
        calculated = (k+1) * log_Z[j][k+1]/6  # η = (1/6) ∂(log Z)/∂K, with six bonds per site
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
