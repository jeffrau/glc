"""Compare with Oitmaa and Zheng, Phys. Rev. B 69, 064416 (2004), Table I.

The table prints 2ⁿ⁺¹ (n+1)! a_n(α), where χ is proportional to 1 + Σ_n a_n(α) Kⁿ, with
K = βJ1 and α = J2/J1. At K = 0 a spin 1/2 has Tχ = 1/4, so Tχ = 1/4 + Σ_n a_n(α) Kⁿ/4.
reference.csv holds the coefficients of Tχ. The observable "Tchi coupling^j" with power n
is the coefficient of α^j Kⁿ.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for phase, data in result.items():
    # The coefficient of Kⁿ is a polynomial in α of degree n. Seven values of α fix it for n ≤ 6.
    runs = {0: data["J1 only"], **{float(alpha): T_chi for alpha, T_chi in data["J1 = 1"].items()}}
    values = [T_chi[:7] for T_chi in runs.values()]
    polynomials = np.linalg.solve(np.vander(list(runs), increasing=True), values)
    for n in range(7):
        for j in range(n + 1):
            series[f"grid_{phase}", f"Tchi coupling^{j}", n] = polynomials[j, n]

    # Beyond n = 6 only the terms with one of the two couplings are known.
    for n in range(7, len(data["J1 only"])):
        series[f"grid_{phase}", "Tchi coupling^0", n] = data["J1 only"][n]
    for n in range(7, len(data["J2 only"])):
        series[f"grid_{phase}", f"Tchi coupling^{n}", n] = data["J2 only"][n]

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
