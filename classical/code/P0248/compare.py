"""Compare with Joseph and Farrell, Phys. Rev. B 14, 5121 (1976), Eq. (8) and the Appendix.

The free energy per spin is
    -βf = -4K(η-1) + ln g + Σ_n F_n/n!.                                                  (8)
The Appendix prints F_1 to F_8 as polynomials in
    G(m,l) = [vˡ + 2uˡ exp(mΛ') cosh(mh)] / gᵐ,  g = 1 + 2 exp(Λ') cosh(h),              (6)
for example F_2 = 56 G(3,2) - 60 G(2,1)². The reference values come from putting these G into
the printed polynomials:
    balanced  weights 1, 1, 1 of S = 0, 1, -1:  G(m,l) = [vˡ + 2uˡ]/3ᵐ
    biased    weights 1, 2, 1 of S = 0, 1, -1:  G(m,l) = [vˡ + (2ᵐ+1)uˡ]/4ᵐ
    path      η = h = Λ = 0, where Λ' = -8K, u = e^(2K) - 1 and v = e^(-K) - 1
For the first two, the observable "v1" with power 3 is the coefficient of u²v in F_3/3!.
For the path, it is the coefficient of Kⁿ in -βf.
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
for name in ("balanced", "biased"):
    ratios = [float(r) for r in result[name]]
    log_Z = np.array(list(result[name].values()))
    size = log_Z.shape[1]

    # GLC gives ln Z in powers of a at fixed b/a. The coefficient of aⁿ is a polynomial
    # in b/a whose terms (b/a)ʲ belong to aⁿ⁻ʲbʲ.
    in_ab = np.zeros((size, size))
    for n in range(1, size):
        for j, c in enumerate(np.polynomial.polynomial.polyfit(ratios, log_Z[:, n], n)):
            in_ab[n-j, j] = c

    # Put in a = ln(1+u) and b = ln(1+v). Row j holds the powers of u in [ln(1+u)]ʲ.
    log = [0] + [(-1)**(k+1)/k for k in range(1, size)]
    powers = [np.eye(size)[0]]
    for j in range(1, size):
        powers.append(np.convolve(powers[-1], log)[:size])
    powers = np.array(powers)
    in_uv = powers.T @ in_ab @ powers

    for n in range(1, size):
        for j in range(n+1):
            series[name, f"v{j}", n] = in_uv[n-j, j]

for n, c in enumerate(result["path"]):
    series["path", "pressure", n] = Fraction(c)

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
