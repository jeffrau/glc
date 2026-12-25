"""Compare with Sykes, J. Math. Phys. 2, 52 (1961), Eqs. (29)-(31), (34) and (36).

The paper prints the reduced susceptibility χ = Σ_r <σ_0 σ_r> in powers of v = tanh K, for the
honeycomb (30), triangular (31) and square (36) lattices. With q neighbours it also writes
    χ = [1 - (q-2)v + v² - 2vU + 8(1+v)² Σ g_r vʳ] / [1-(q-1)v]²,                    (23)
where -JU is the energy per site, and lists g_r for the honeycomb (29) and triangular (34) lattices.

The even part of the honeycomb series χ_H is a sum over one sublattice, a triangular lattice:
    χ_T(v) = [χ_H(w) + χ_H(-w)]/2,  w² = v(1+v)/(1+v³) = v/(1-v+v²).                 (26)
This gives the even powers of Eq. (30) beyond w^16 from the triangular lattice.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of a polynomial or power series a and a power series b, to the order of b."""
    return [sum(a[j]*b[n-j] for j in range(min(n+1, len(a)))) for n in range(len(b))]

def compose(a, x):
    """The power series a(x), where x is itself a power series with no constant term."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    return compose(a, [Fraction(n % 2, max(n, 1)) for n in range(len(a))])

series = {(name, "chi"): in_v([Fraction(c) for c in result[name]["T chi"]]) for name in result}
chi_T, chi_H = series["tri_ising", "chi"], series["hon_ising", "chi"]

# Solve Eq. (23) for g_r, with U = d(ln Z)/dK.
for name, q in [("hon_ising", 3), ("tri_ising", 6)]:
    log_Z = [Fraction(c) for c in result[name]["log Z"]]
    U = in_v([n*c for n, c in enumerate(log_Z)][1:])
    rest = times([1, -2*(q-1), (q-1)**2], series[name, "chi"])
    rest[0] -= 1
    rest[1] += q - 2
    rest[2] -= 1
    for n in range(1, len(rest)):
        rest[n] += 2*U[n-1]
    inverse_square = [(-1)**n * (n+1) for n in range(len(rest))]  # 1/(1+v)²
    series[name, "residual"] = [c/8 for c in times(inverse_square, rest)]

# Invert Eq. (26), v = w² (1 - v + v²). Each pass fixes one more power of w².
v = [0]*len(chi_T)
for _ in range(len(v)):
    bracket = [b - a for a, b in zip(v, times(v, v))]
    bracket[0] += 1
    v = [0] + bracket[:-1]
even = {2*n: c for n, c in enumerate(compose(chi_T, v))}
series["hon_ising", "even"] = even

# The honeycomb series itself goes to w^16. Its even powers must be the same.
assert all(even[n] == chi_H[n] for n in range(0, len(chi_H), 2))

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
