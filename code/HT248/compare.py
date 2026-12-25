"""Compare with Batchelor, Guan, Oelkers and Foerster, J. Stat. Mech. (2004) P10017,
Eqs. (44) and (62).

The free energy per site is
    -f/T = ln Q₁ + c₁ (J/T) + c₂ (J/T)² + c₃ (J/T)³.
With q_k = Q_k/Q₁ᵏ, the paper has
    c₁ = 2q₂,  c₂ = 3q₂ - 6q₂² + 3q₃,
    c₃ = (10/3)q₂ - 18q₂² + (80/3)q₂³ + 8q₃ - 24q₂q₃ + 4q₄.
Q_k is the sum of all products of k different factors exp(-μ_i/T), where μ_i are the onsite
energies. Q₄ = 0 for spin 1. reference.csv holds these coefficients at D = 1/2, h = 1/4 and
T = 1 or 2. The tolerances allow for rounding errors in the powers of J extracted here.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for chain, run in result.items():
    for T, log_Z in zip([1, 2], np.transpose(run["log Z"])):
        # The polynomial through all values of J. The coefficient of (J/T)ⁿ is Tⁿ times that of Jⁿ.
        polynomial = np.polynomial.Polynomial.fit(run["J"], log_Z, len(log_Z) - 1).convert()
        series[f"{chain},{T}"] = polynomial.coef[:4] * T**np.arange(4)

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
