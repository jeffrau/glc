"""Compare with Rojas et al., arXiv:cond-mat/0210068, Eq. (2).

The free energy per site of the spin-1 chain is printed as
    W = -log(3)/β + Σ_n βⁿ Σ (rational number) Jᵃ hᵇ Δᶜ Dᵈ,  a + b + c + d = n + 1,
for n = 0 to 5. In reference.csv the powers a, b, c, d name each term. For example 2010 is J²Δ.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# log Z = -βW. The coefficient of βⁿ in W is therefore minus that of βⁿ⁺¹ in log Z.
W = -np.array([run["log_partition"][1:] for run in result])

# Fit each coefficient to a polynomial in J, h and Δ at D = 1. J and h have even powers only:
# rotating every second spin by π about z reverses J, and turning all spins over reverses h.
coefficients = {}
for n in range(6):
    powers = [(a, b, c) for a in range(0, n+2, 2) for b in range(0, n+2-a, 2) for c in range(n+2-a-b)]
    terms = [[run["J"]**a * run["h"]**b * run["Delta"]**c for a, b, c in powers] for run in result]
    fit = np.linalg.lstsq(terms, W[:, n])[0]
    for (a, b, c), value in zip(powers, fit):
        coefficients[f"{a}{b}{c}{n+1-a-b-c}", n] = value

for row in reference:
    calculated = coefficients.pop((row["observable"], int(row["power"])))
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
print("largest coefficient of a term absent from the paper:", max(map(abs, coefficients.values())))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
