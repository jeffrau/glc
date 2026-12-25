"""Compare with Jou and Chen, Phys. Lett. A 43, 79 (1973).

At order n the paper prints an integer polynomial in the anisotropy ζ = Jz/Jx,
    2ⁿ n! × (nth coefficient of the variance of 2Sˣ) = a_0 + a_1 ζ + ... + a_{n-1} ζⁿ⁻¹.
Fit it to the nine values of ζ in result.json and round to the nearest integer.
"""
import csv
import json
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

a = {}
for lattice, samples in result.items():
    zeta = [z for z, _ in samples]
    variance = np.array([series for _, series in samples])
    for n in range(1, 8):
        fit = np.polynomial.polynomial.polyfit(zeta, 2**n * factorial(n) * variance[:, n], n-1)
        a[lattice, n] = np.rint(fit).astype(int)

for row in reference:
    k = int(row["observable"].removeprefix("a_"))
    calculated = a[row["model"], int(row["power"])][k]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
