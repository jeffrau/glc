"""Compare with Zheng, Singh and Oitmaa, Phys. Rev. B 55, 8052 (1997), Table I.

The table lists the coefficients a_{n,m} in
    T χ(T) = Σ_{n,m} a_{n,m} yⁿ β^m,  y = J∥/J⊥ (y₂ in the paper),  β = J⊥/T,
with χ per spin, to ten digits. GLC gives the series of χ, which starts one power of β later.
Table II, the magnetization at T = 0, is not compared.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# At each power of β, fit a polynomial in y to the ten ratios.
y = [ratio for ratio, _ in result]
T_chi = np.array([chi[1:] for _, chi in result])
a = [np.polynomial.polynomial.polyfit(y, T_chi[:, m], m) for m in range(10)]
print("a_{2,2}, which the table leaves out:", a[2][2])

for row in reference:
    n = int(row["observable"].removeprefix("Tchi coupling^"))
    calculated = a[int(row["power"])][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
