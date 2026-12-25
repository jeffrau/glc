"""Compare with Das et al., Phys. Rev. B 38, 4716 (1988), Fig. 1, curves B and C.

The figure shows the reciprocal susceptibility against τ = k_B T/(|J1| S(S + 1)), from the
series of Eq. (9) through fifth order,
    N g² μ_B²/(χ|J1|) = 3τ (1 + Σ b_n/τⁿ).
With |J1| = 1 this is T/(Tχ), where 1/(Tχ) is a series in β = 1/(S(S + 1) τ).
reference.csv has points read from the figure, with an allowance of five pixels. The model
is 5R and x is τ.

B and C are the paper's [2,3] and [3,2] Padé approximants. It does not say which degree comes
first. Its [1,4] curve lies between the two. That is true here if the first number is the
degree of the denominator, and not if it is the degree of the numerator.
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

degrees = {"B": (3, 2), "C": (2, 3)}  # of the numerator and denominator

for row in reference:
    beta = 1/(2.5*3.5*float(row["x"]))
    T_chi = glc.Series(result[row["model"]][1:])
    numerator, denominator = degrees[row["observable"]]
    calculated = glc.pade(T_chi.reciprocal(), numerator, denominator).evaluate(beta)/beta
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
