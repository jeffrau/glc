"""Compare with Wang and Lee, Phys. Rev. B 29, 5156 (1984), Tables I and II.

The tables list the integers α and β in the free energy and magnetization per spin,
    -βF = -βF₀ + Σ_n A_n Kⁿ,  A_n = 1/(2 n!) Σ_mp α_mp cᵐ b²ᵖ,                       (8), (9)
    M = b + Σ_n B_n Kⁿ,       B_n = 1/(2 n!) Σ_mp β_mp cᵐ b²ᵖ⁺¹,                    (12), (13)
with n ≥ 2 and K = βJ. The reference values are these sums at the b and c of the three single
spins in reproduce.py. The observable "a" is A_n, "b" is B_n and "slope" is B_n/b at b = 0.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name in ("zero", "doublet"):
    # At b = 0 the magnetization vanishes, so A_n is the coefficient of ln Z.
    series[name, "a"] = [Fraction(c) for c in result[name]["log Z"]]

    # Eq. (14), 1/χ = 1/χ₀ - 12J, separates χ₀ from the true susceptibility χ.
    # With C = kTχ and D = kTχ₀ it reads D = C - 12K C D.
    C = [Fraction(c) for c in result[name]["T chi"]]
    D = []
    for n in range(len(C)):
        D.append(C[n] - 12*sum(C[i]*D[n-1-i] for i in range(n)))
    # D = dM/dy, and db/dy = c = C[0] at b = 0, so D = c (1 + Σ slope_n Kⁿ).
    series[name, "slope"] = [d/C[0] for d in D]

# In the paper the bonds are -J (S_i - M)(S_j - M). GLC has b in place of M. The free energy is
# stationary in M, and M - b starts at K², so the two agree through K⁴.
b, c = 1/4, 3/4
series["biased", "a"] = result["biased"]["log Z"]
# The stationary point also gives B_n = dA_n/dy. The derivative acts on the weights, which gives
# <S> - b, and on the b in the 12 bonds of a spin, where db/dy = c - b²:
#     Σ B_n Kⁿ = (<S> - b) [1 - 12K (c - b²)].
s = result["biased"]["S-b"]
series["biased", "b"] = [s[0]] + [s[n] - 12*(c - b**2)*s[n-1] for n in range(1, len(s))]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
