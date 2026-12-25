"""Compare with Zheng, Singh, McKenzie and Coldea, Phys. Rev. B 71, 134422 (2005), Table I.

The paper lists integers c_{m,n} for the dimensionless susceptibility, Eqs. (3) and (4),
    T χ/(N_A g² μ_B²/k) = Σ_n (J2/T)ⁿ Σ_m c_{m,n} yᵐ/(4ⁿ⁺¹ n!),  y = J1/J2.
At order n, c_{m,n} is therefore the coefficient of J1ᵐ J2ⁿ⁻ᵐ in 4ⁿ⁺¹ n! × (variance of Sᶻ).
In reference.csv "c_3" with power 5 is c_{3,5}.
"""
import csv
import json
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J2, J1, variance = (np.array(column, dtype=float) for column in zip(*result))
largest = np.maximum(abs(J1), abs(J2))

c = {}
for n in range(11):
    m = np.arange(n + 1)
    terms = J1[:, None]**m * J2[:, None]**(n-m)
    values = 4**(n+1) * factorial(n) * variance[:, n]
    # Least squares over all couplings. Dividing by the largest one to the power n
    # gives every run a similar weight.
    c[n] = np.linalg.lstsq(terms / largest[:, None]**n, values / largest**n)[0]

for row in reference:
    m = int(row["observable"].removeprefix("c_"))
    calculated = c[int(row["power"])][m]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
