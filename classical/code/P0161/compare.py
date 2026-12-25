"""Compare with Butera, Comi and Marchesini, Phys. Rev. B 40, 534 (1989), Tables I and II.

Table I lists C(x) = <S_0·S_x> for x = (1, 0), (2, 0) and (1, 1), in powers of β. Table II lists
χ = Σ_x C(x), the moments Σ_x |x| C(x) and Σ_x x² C(x), and d_r in the mass gap,
    m = -log(β/2) + Σ_r d_r β^r.                                                    (2.9)
"""
import csv
import json
from fractions import Fraction
from collections import defaultdict
from math import sqrt

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# There are two bonds per spin, so <S_0·S_x> = (1/2) d(log Z)/dβ for nearest neighbours.
log_Z = [Fraction(c) for c in result["log Z"]]
nn = [n*log_Z[n]/2 for n in range(1, len(log_Z))]

# S_0·S_x has two equal components, so it is twice the correlation of Sˣ.
chi = [2*Fraction(c) for c in result["T chi"]]
C = {(x, y): [2*c for c in correlation] for (x, y, _), correlation in result["correlations"]}
m1 = [sum(sqrt(x*x + y*y) * c[n] for (x, y), c in C.items()) for n in range(11)]
m2 = [sum((x*x + y*y) * c[n] for (x, y), c in C.items()) for n in range(11)]

# Mass gap. The Fourier transform of C at k_y = 0 has its nearest pole at k_x = im.
# Sum C over y and invert it, Σ_x' D(x-x') Σ_y C(x', y) = δ(x). Then Σ_x D(x) exp(mx) = 0.
# Here D[n][x] is the coefficient of βⁿ in D(x).
D = [{0: 1}]
for n in range(1, 11):
    D.append(defaultdict(float))
    for (x, y), c in C.items():
        for j in range(1, n+1):
            for x2, d in D[n-j].items():
                D[n][x+x2] -= c[j]*d

def exponential(a):
    """exp of the power series a, which has no constant term."""
    c = [1]
    for n in range(1, len(a)):
        c.append(sum(j*a[j]*c[n-j] for j in range(1, n+1)) / n)
    return c

# Insert exp(m) = (2/β) exp(s) with s = Σ d_r β^r. A term βⁿ of D(x) becomes 2ˣ βⁿ⁻ˣ exp(xs).
# At each power β^p the nearest-neighbour term contributes -d_p, which must cancel the rest.
# Apart from that term, D(x) has no power below β^(3|x|). The first missing order of the
# correlations, β¹¹, then has x ≤ 3 and affects s only from β⁸ on.
s = [0]
for p in range(1, 8):
    s.append(0)
    s[p] = sum(d * 2.0**x * exponential([x*t for t in s])[p-n+x]
               for n in range(11) for x, d in D[n].items() if 0 <= p-n+x <= p)

series = {("sq_rot", "nn"): nn, ("sq_rot", "axial2"): C[2, 0], ("sq_rot", "diag"): C[1, 1],
          ("sq_rot", "chi"): chi, ("sq_rot", "mu1"): m1, ("sq_rot", "mu2"): m2, ("sq_rot", "mass"): s}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
