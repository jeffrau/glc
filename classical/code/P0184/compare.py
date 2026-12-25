"""Compare with Orrick, Nickel, Guttmann and Perk, J. Stat. Phys. 102, 795 (2001).

highTempIsing.txt on the authors' web page lists the coefficients of tⁿ in
    β⁻¹χ = Σ_{M,N} <σ_00 σ_MN>  (Eq. 1.8, with zero magnetization),
where t = s/2 = sinh(2K)/2. Its first line is the constant term.
"""
import csv
import json
from fractions import Fraction
from math import comb

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

# Rewrite the series in K as a series in t, using
#     K = arcsinh(2t)/2 = Σ_j (-1)ʲ (2j choose j) t²ʲ⁺¹/(2j+1).
in_K = [Fraction(c) for c in result["T chi"]]
K = [Fraction(0)]*len(in_K)
for j in range(len(K)//2):
    K[2*j+1] = Fraction((-1)**j * comb(2*j, j), 2*j+1)
chi = [Fraction(0)]*len(in_K)
for c in reversed(in_K):
    chi = times(chi, K)
    chi[0] += c

for row in reference:
    calculated = chi[int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
