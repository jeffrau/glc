"""Compare with Obokata, Ono and Oguchi, J. Phys. Soc. Jpn. 23, 516 (1967), pp. 517 and 518.

Eq. (3) defines χ₀ = 1 + Σ_n j_n xⁿ/(2ⁿ n!). The paper prints j_n as an integer polynomial,
    j_n = c₀ aⁿ + c₁ aⁿ⁻² b² + c₂ aⁿ⁻⁴ b⁴ + ...
Fit it to the four values of b at a = 1 in result.json and round to the nearest integer.
"""
import csv
import json
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

coefficients = {}
for lattice, samples in result.items():
    b = np.array([b for b, _ in samples])
    chi = np.array([series for _, series in samples])
    for n in range(1, 8):
        c = np.polynomial.polynomial.polyfit(b**2, 2**n * factorial(n) * chi[:, n], n//2)
        for k in range(n//2 + 1):
            coefficients[lattice, f"a^{n-2*k} b^{2*k}"] = round(c[k])

for row in reference:
    calculated = coefficients[row["model"], row["observable"]]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
