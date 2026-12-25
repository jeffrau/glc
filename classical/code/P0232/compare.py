"""Compare with Butera and Comi, Phys. Rev. B 46, 11141 (1992), Section II, for n = 2.

The paper prints the coefficients of βʳ as functions of n, through r = 8, for
    G(e₁) = <[s(0)·s(e₁)]²> for nearest neighbours ("near" in reference.csv),
    m⁽ˡ⁾ = Σ_x |x|ˡ C(x),  C(x) = <[s(0)·s(x)]²> - 1/n, Eqs. (3) and (4),
with l = 0 ("chi", the susceptibility) and l = 2 ("two"). reference.csv has their values at n = 2.

For n = 2 the planar rotators S of reproduce.py give
    G(e₁) = [1 + <S(0)·S(e₁)>]/2,  C(x) = <S(0)·S(x)>/2,
in powers of K = β/4.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Series in K for <S(0)·S(x)>. There are two bonds per spin, so its value for nearest
# neighbours is (1/2) d(log Z)/dK.
log_Z = [Fraction(c) for c in result["log Z"]]
near = [r*log_Z[r]/2 for r in range(1, len(log_Z))]

# S(0)·S(x) has two equal components, so it is twice the correlation of Sˣ.
chi = [2*Fraction(c) for c in result["T chi"]]
second = [sum(2 * (x*x + y*y) * Fraction(correlation[r]) for (x, y, _), correlation in result["correlations"])
          for r in range(9)]

# Change to series in β for G and C.
series = {name: [c / (2 * 4**r) for r, c in enumerate(a)]
          for name, a in [("near", near), ("chi", chi), ("two", second)]}
series["near"][0] += Fraction(1, 2)

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
