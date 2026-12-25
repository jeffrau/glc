"""Compare with Rushbrooke and Eve, J. Math. Phys. 3, 185 (1962).

With u = tanh K, the partition function per site is Z = 2 (cosh K)³ L(u). The paper prints
    L(u) in Eq. (6) and ln L(u) in Eq. (8),
    ln Z = ln 2 + (3/2) [u² + 5/2 u⁴ + ...]                                         (9)
    C/k = 3K² [1 + 11u² + ...]                                                      (11)
    C/k = 3K² + 33K⁴ + ...                                                          (12)
and p_n, the number per site of closed polygons with n bonds that visit no site twice.
"""
import csv
import json
from fractions import Fraction
from math import prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_u(a):
    """Rewrite a series in K as a series in u = tanh K, using K = u + u³/3 + u⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

def exponential(a):
    """exp of the power series a, which has no constant term."""
    c = [1]
    for n in range(1, len(a)):
        c.append(sum(j*a[j]*c[n-j] for j in range(1, n+1)) / n)
    return c

series = {}

# GLC's series leaves out the constant ln 2.
log_Z = [Fraction(c) for c in result["ising"]]
series["sc_ising", "pressure_bracket"] = [c * Fraction(2, 3) for c in in_u(log_Z)]

# ln L = ln Z - ln 2 - 3 ln cosh K, with ln cosh K = u²/2 + u⁴/4 + u⁶/6 + ...
log_L = in_u(log_Z)
for n in range(2, len(log_L), 2):
    log_L[n] -= Fraction(3, n)
series["sc_ising", "logz"] = log_L
series["sc_ising", "partition"] = exponential(log_L)

# C/k = K² d²(ln Z)/dK².
cv = [n*(n-1)*c for n, c in enumerate(log_Z)]
series["sc_ising", "cv"] = cv
series["sc_ising", "heat_bracket"] = in_u([c/3 for c in cv[2:]])

# Give the vectors d components and length √d. The coefficient of Kⁿ is then dⁿ times that of
# unit vectors. Every closed loop gives a factor d, and every return to a site at least one more.
# As d → 0 only single loops that visit each site once are left, and ln Z → d Σ p_n Kⁿ for n > 2.
vectors = {int(d): [Fraction(c) for c in a] for d, a in result["vectors"].items()}

def polygons(n):
    """p_n, the value at d = 0 of dⁿ⁻¹ times the unit-vector coefficient."""
    # This is a ratio of two polynomials in d. The average of 2j components of one vector has
    # the denominator (d+2)(d+4)...(d+2j-2). At most n/j sites of a graph with n bonds have 2j
    # or more, and rotation symmetry makes the average over the last of these sites trivial.
    def denominator(d):
        return prod((d+2*j-2)**(n//j-1) for j in range(2, n//2+1))

    # ln Z grows at most like d, so the numerator has the same degree as the denominator.
    degree = sum(n//j-1 for j in range(2, n//2+1))
    numerator = {d: d**(n-1) * a[n] * denominator(d) for d, a in vectors.items()}
    nodes = range(1, degree+2)

    def interpolate(x):
        return sum(numerator[d] * prod(Fraction(x-e, d-e) for e in nodes if e != d) for d in nodes)

    # The values of d that were not needed test the form above.
    assert all(interpolate(d) == y for d, y in numerator.items())
    return interpolate(0) / denominator(0)

series["sc_ising", "polygon"] = {n: polygons(n) for n in (4, 6, 8, 10)}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
