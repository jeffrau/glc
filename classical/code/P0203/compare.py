"""Compare with Ferer, Phys. Rev. B 18, 6265 (1978), Table IV.

The table lists the coefficients b_nj in Eq. (8), the staggered susceptibility at fixed M,
    χ_s = Σ_nj b_nj M²ʲ tⁿ,  t = (u - 1)/4,  u = exp(4K).
In reference.csv the model "m121mj" stands for the terms in M²ʲ, and the power is n.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

N = 8  # GLC gives χ_s through eight powers of K and h together.

def polynomial(points):
    """Coefficients of the polynomial through the points {x: y}, lowest power first."""
    total = [Fraction(0)]*len(points)
    for x, y in points.items():
        term = [Fraction(y)]
        for z in points:
            if z != x:  # Multiply by (X - z)/(x - z).
                term = [(a - z*b)/(x - z) for a, b in zip([0]+term, term+[0])]
        total = [a + b for a, b in zip(total, term)]
    return total

# Double series {(i, j): coefficient of Kⁱ hʲ}. In a run with h = rK the term Kⁱ hʲ
# contributes rʲ to the coefficient of Kⁿ, n = i + j. Only even j occur.
log_Z, chi = {}, {}
for n in range(N+1):
    for series, name in ((log_Z, "ln Z"), (chi, "chi_s")):
        in_r2 = polynomial({int(r)**2: run[name][n] for r, run in result.items()})
        for k in range(n//2 + 1):
            series[n-2*k, 2*k] = in_r2[k]

def times(a, b):
    """Product of two double series."""
    c = defaultdict(Fraction)
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if i + j + k + l <= N:
                c[i+k, j+l] += x*y
    return c

# h/M = 1/(1 - d) = 1 + d + d² + ..., where M = ∂(ln Z)/∂h and d = 1 - M/h starts at first order.
d = {(i, j-2): -j*c for (i, j), c in log_Z.items() if j > 0 and (i, j) != (0, 2)}
h_over_M = {(0, 0): Fraction(1)}
for _ in range(N):
    h_over_M = times(d, h_over_M)
    h_over_M[0, 0] += 1

# Replace h by M in χ_s with Lagrange's inversion formula. For m > 0 the coefficient of Mᵐ
# is 1/m times the coefficient of hᵐ⁻¹ in (∂χ_s/∂h) (h/M)ᵐ.
fixed_M = {0: [chi[n, 0] for n in range(N+1)]}
product = {(i, j-1): j*c for (i, j), c in chi.items() if j > 0}
for m in range(2, N+1, 2):
    product = times(times(product, h_over_M), h_over_M)
    fixed_M[m] = [product[n, m-1]/m for n in range(N-m+1)]

def in_t(a):
    """Rewrite a series in K as a series in t, using K = ln(1 + 4t)/4 = t - 2t² + 16t³/3 - ..."""
    K = [Fraction(0)] + [Fraction((-4)**(n-1), n) for n in range(1, len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [sum(total[j]*K[n-j] for j in range(n)) for n in range(len(a))]
        total[0] += c
    return total

b = {m//2: in_t(a) for m, a in fixed_M.items()}

for row in reference:
    j = int(row["model"].removeprefix("m121m"))
    calculated = b[j][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
