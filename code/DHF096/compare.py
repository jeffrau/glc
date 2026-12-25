"""Compare with Uhrig, Phys. Rev. Lett. 79, 163 (1997), Eqs. (2) and (4).

  t0 ... t34   Eq. (2), hopping amplitudes of one triplet in units of J, named as in Fig. 2.
               t0_l1_m2_A0_B1 is the coefficient of λ¹ μ² A⁰ B¹, with A = 1 - 2α, B = 1 - 2β.
  chi1, chi2   Eq. (4), χ = (χ0/T)(1 + χ1/T + χ2/T² + ...).
               chi2_Jl1_Jm0_Ja0_Jb1 is the coefficient of J_λ J_β in χ2.
At fourth order Eq. (2) has terms for A = B = 0 only. It has none in λμ³ there, so these are
compared with zero. The formulas are compared as printed, except that (...)/λ²μ/256 in t21 is read
as (...)λ²μ/256. Knetter and Uhrig, Phys. Rev. B 63, 094401 (2001), note [13], correct twelve terms
of Eq. (2). Eq. (4) lacks the term J_μ J_α/2 in χ2.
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

# χ over the Curie term 1/(4T) gives χ1 and χ2. With two couplings on, χ2 also has the two
# squares, and subtracting them leaves the mixed term.
chi = {(first, second): (c[2]/c[1], c[3]/c[1]) for first, second, c in result["susceptibility"]}
names = ["lambda", "mu", "alpha", "beta"]
for (first, second), (chi1, chi2) in chi.items():
    if first == second:
        series["chi1" + "".join(f"_J{x[0]}{int(x == first)}" for x in names)] = chi1
    else:
        chi2 -= chi[first, first][1] + chi[second, second][1]
    series["chi2" + "".join(f"_J{x[0]}{(x == first) + (x == second)}" for x in names)] = chi2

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
