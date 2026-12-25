"""Compare with Tsuboi, cond-mat/0510458 (2005), Eqs. (4.2)-(4.6) and the Appendix.

The paper gives, Eqs. (3.18) and (4.1), with J = 1 and per site,
    ln Z = -βf = -βΔ + Σ_n b_n βⁿ.
    b   the b_n of Eqs. (4.2)-(4.6) at Δ = 5/4 and zero chemical potential, where they are
        numbers. The Q_a in them are given by Eq. (A.1.1).
    C   the specific heat at Δ = 1, Eqs. (A.1.2)-(A.1.9). C = -T ∂²f/∂T², so its coefficient
        of βⁿ is n(n-1) b_n.
The model "r+1|s+1" gives the numbers of states with p(a) = 0 and 1. The letter a marks Δ = 5/4.
GLC gives the coefficients in floating point, and the tolerance allows for rounding.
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
    n = int(row["power"])
    b = run["log Z"][n] + (run["Delta"] if n == 1 else 0)
    calculated = n*(n - 1)*b if row["observable"] == "C" else b
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
