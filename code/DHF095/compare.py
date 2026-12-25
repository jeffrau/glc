"""Compare with Knetter and Uhrig, Phys. Rev. B 63, 094401 (2001), note [13].

The note corrects the hopping amplitudes t0, t10, t11 and t21 of one triplet in Eq. (2) of
Uhrig, Phys. Rev. Lett. 79, 163 (1997), in units of J. For example, t0_l1_m2_A0_B1 is the
coefficient of λ¹ μ² A⁰ B¹ in t0, with A = 1 - 2α and B = 1 - 2β. The two terms A B λμ² and
B² λμ² are gone from the corrected t0, so they are compared with zero.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# Fit the polynomials in μ, A and B at each order n. With λ = 1 a term in μᵐ has n - m powers
# of λ. Each power of A comes with one of λ, and each power of B with one of μ.
for n in range(5):
    runs = [run for run in result["hopping"] if n < 4 or run["A"] == run["B"] == 0]
    mu, A, B = np.array([[run["mu"], run["A"], run["B"]] for run in runs]).T
    powers = [(m, a, b) for m in range(n+1) for a in range(n-m+1) for b in range(m+1)
              if n < 4 or a == b == 0]
    matrix = np.array([mu**m * A**a * B**b for m, a, b in powers]).T
    for name in result["hopping"][0]["t"]:
        t = np.array([run["t"][name][n] for run in runs])
        coefficients = np.linalg.lstsq(matrix, t)[0]
        for (m, a, b), c in zip(powers, coefficients):
            series[f"{name}_l{n-m}_m{m}_A{a}_B{b}"] = c

for row in reference:
    calculated = series[row["observable"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
