"""Compare with Ho-Ting-Hun and Oitmaa, J. Phys. A 8, 1920 (1975), Eq. (8).

The paper expands the zero-field susceptibility per spin, Σ_r <σ_0 σ_r>, in v = tanh K with
K = J/kT. GLC expands it in K, and K = arctanh v = v + v³/3 + v⁵/5 + ...
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    chi_K = [Fraction(c) for c in json.load(f)]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

orders = range(len(chi_K))
K = [Fraction(n % 2, max(n, 1)) for n in orders]  # arctanh v in powers of v
power = [Fraction(n == 0) for n in orders]        # Kᵐ in powers of v, from m = 0
chi = [0 for n in orders]
for c in chi_K:
    chi = [a + c*b for a, b in zip(chi, power)]
    power = [sum(power[j]*K[n-j] for j in range(n+1)) for n in orders]

for row in reference:
    calculated = chi[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
