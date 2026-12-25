"""Compare with Batchelor, Guan, Oelkers and Tsuboi, Adv. Phys. 56, 465 (2007), Appendices A and B.

The free energy per rung, Eqs. (128) and (138), is
    -f/T = ln Q₁ + c₁ (J∥/T) + c₂ (J∥/T)² + ...
With q_k = Q_k/Q₁ᵏ, the appendices give
    c₁ = 2q₂,  c₂ = 3q₂ - 6q₂² + 3q₃,
    c₃ = (10/3)q₂ - 18q₂² + (80/3)q₂³ + 8q₃ - 24q₂q₃ + 4q₄,
and Appendix A also c₄ and c₅. Q_k is the sum of all products of k different factors
exp(-μ_i/T), Eq. (114), where μ_i are the rung energies. For the six-state ladder Appendix B
writes out Q₃ with all 20 products. The preprint, cond-mat/0512489, leaves out six of them.
reference.csv holds the coefficients at the rung energies of reproduce.py and T = 1 or 2.
The tolerances allow for rounding errors in the powers of J∥ extracted here.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for ladder, run in result.items():
    for T, log_Z in zip([1, 2], np.transpose(run["log Z"])):
        # The polynomial through all values of J∥. The coefficient of (J∥/T)ⁿ is Tⁿ times
        # that of J∥ⁿ.
        polynomial = np.polynomial.Polynomial.fit(run["J"], log_Z, len(log_Z) - 1).convert()
        series[f"{ladder},{T}"] = polynomial.coef[:6] * T**np.arange(6)

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
