"""Compare with Tsuboi and Takahashi, J. Phys. Soc. Jpn. 74, 898 (2005), Table 1 and
Eqs. (4.14)-(4.16).

The paper gives, Eqs. (3.7) and (4.1),
    ln Z = -βf = -βJΔ + ln T(0),   ln T(0) = ln Q₁ + Σ_n b_n (βJ)ⁿ   per site.
The b_n are polynomials in Δ and in Q_k/Q₁ᵏ, where Q_k is the sum of all products of k
different factors exp(βμ_a). reference.csv holds the coefficients of βⁿ after everything is
expanded in β at fixed μ, with J, Δ and μ as in reproduce.py.
    logZ   two colours, model "Δ,h", Table 1. Q₁ = 2 cosh βh and Q₂/Q₁² = 1/(2 cosh βh)².
           The constant JΔ/2 of the Hamiltonian is left out: ln Z = -βJΔ/2 + ln T(0).
    logT   ln T(0) for three to five colours, Eqs. (4.14)-(4.16). GLC gives these in floating
           point, and the tolerance allows for rounding.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name, run in result.items():
    if "," in name:  # two colours
        series[name] = [Fraction(c) for c in run]
    else:
        series[name] = np.array(run["log Z"])
        series[name][1] += run["J"]*run["Delta"]  # ln T(0) = ln Z + βJΔ

# "eta=i" is η = iπ/3, or Δ = 1/2. Reversing the chain changes the sign of sinh η, so ln Z only
# has even powers of sinh η, and sinh²η = Δ² - 1. The coefficient of βⁿ is therefore a
# polynomial in Δ of degree n. Fix it from the four real values of η.
names = ["eta=0", "eta=1", "eta=1.5", "Delta=2"]
Delta = [result[name]["Delta"] for name in names]
series["eta=i"] = [None] + [
    np.polynomial.Polynomial.fit(Delta, [series[name][n] for name in names], n)(0.5)
    for n in (1, 2, 3)]

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    source = Fraction(row["source"])
    residual = calculated - (source if isinstance(calculated, Fraction) else float(source))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
