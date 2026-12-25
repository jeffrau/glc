"""Compare with Dekeyser and Rogiers, Physica A 81, 72 (1975), Tables I and II, at H1 = H2 = 0.

The tables list integers A(n,i,j) and B(n,i,j) in the expansions of Eqs. (14) and (21),
    (1/N) ln Z  = -ln x + Σ A(n,i,j) (βJ)ⁿ xⁱ yʲ/(n-1)!,
    Y - 1 + n3 = Σ B(n,i,j) (βJ)ⁿ⁻¹ xⁱ yʲ/(n-1)!,
where Y = (1/N) Σ_ij <a†_i a_j + a_i a†_j> and n3 is the occupation of the state Sᶻ = -1.
Without fields the three states have equal weight, so x = 1/3 and y = 1. The published values
are the coefficients of βⁿ in ln Z and Y from these sums.
n3 follows from ln Z by Eq. (17), which needs a minus sign,
    n3 = -x [1 - x(1+y)] ∂(ln Z/N)/∂x.
As printed it would give n3 = -1/3 at infinite temperature in place of +1/3.

Y equals the variance of Σ_i (a_i + a†_i) per site, because the model is symmetric under
rotations that change the phase of a.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

quantity = {"logZ": "ln Z", "Y": "variance of X"}
for row in reference:
    calculated = result[row["model"]][quantity[row["observable"]]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
