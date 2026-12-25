"""Compare with Baker, Phys. Rev. B 15, 1552 (1977), Eqs. (2.12) and (2.14).

Λ is the partition function per site with energies measured from the aligned state, as a
function of the density x of overturned spins. In zero field x = 1/2, and Eq. (2.11) reads
    ∂²(ln Λ)/∂x² = 4/χ,  ∂⁴(ln Λ)/∂x⁴ = -48 (∂²χ/∂H²)/χ⁴.
The paper prints them as 4{1 - 2du + ...} and 96{1 - 6du² + ...}, with u = tanh K. The
coefficients in braces are polynomials in d. reference.csv holds their values at d = 2, 3 and 4.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(len(a))]

def inverse(a):
    """1/a for a power series."""
    c = [1/a[0]]
    for n in range(1, len(a)):
        c.append(-sum(a[j]*c[n-j] for j in range(1, n+1))/a[0])
    return c

def in_u(a):
    """Rewrite a series in K as a series in u = tanh K, using K = u + u³/3 + u⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

series = {}
for i, d in enumerate("234"):
    chi, chi2 = in_u(result[d]["chi"]), in_u(result[d]["d2chi/dH2"])
    second = inverse(chi)
    # -48 (∂²χ/∂H²)/χ⁴, divided by 96.
    square = times(second, second)
    fourth = [-c/2 for c in times(chi2, times(square, square))]
    series[f"m116m{2*i}", "second"] = second
    series[f"m116m{2*i+1}", "four"] = fourth

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
