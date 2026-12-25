"""Compare with Abe, Dotera and Ogawa, Prog. Theor. Phys. 85, 509 (1991), Tables II and III.

The tables list a_r, defined by Eqs. (1.6) and (1.7) with z the number of neighbours,
    (1/L) ln Z = ln 2 + (z/2) ln cosh K + Σ_r a_r wʳ,  w = tanh K.
Table II is for the honeycomb lattice, where only even r occur. It lists b_r = a_2r.

"logz" is the expansion on each lattice itself. "triangle_logz" goes further by starting from
the triangular lattice. Summing over the spin s at the centre of a star with bonds h gives a
triangle with bonds v,
    Σ_s Π_i (1 + h s s_i) = 2 (1 + v³)⁻¹ Π_<ij> (1 + v s_i s_j),  h² = v/(1 - v + v²).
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
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def substitute(a, x):
    """The power series a_0 + a_1 x + a_2 x² + ..., where x is a power series itself."""
    total = [Fraction(0)]*len(x)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

def table(ln_Z, z):
    """The coefficients a_r from the series of ln Z in K."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(ln_Z))]  # K = w + w³/3 + w⁵/5 + ...
    a = substitute([Fraction(c) for c in ln_Z], K)
    for n in range(2, len(a), 2):
        a[n] -= Fraction(z, 2*n)  # ln cosh K = w²/2 + w⁴/4 + w⁶/6 + ...
    return a

honeycomb = table(result["hon_ising"], 3)
kagome = table(result["kag_ising"], 4)
triangular = table(result["tri_ising"], 6)

# ln(1 + v³) = v³ - v⁶/2 + v⁹/3 - ...
ln_1v3 = [Fraction((-1)**(n//3 - 1), n//3) if n and n % 3 == 0 else 0 for n in range(39)]
# h² = v/(1 - v + v²) = v + v² - v⁴ - v⁵ + v⁷ + ..., with signs that repeat after six terms.
h2 = [[0, 1, 1, 0, -1, -1][n % 6] for n in range(39)]
# The inverse, v as a series in h², from v = h² (1 - v + v²).
v = [0, 1]
for n in range(2, 20):
    v.append(times(v, v)[n-1] - v[n-1])

# Honeycomb from triangular. Every spin on one honeycomb sublattice is the centre of a star.
# Summing over them leaves half as many spins, on a triangular lattice. Therefore
#     2 Σ a_r(honeycomb) hʳ = Σ a_r(triangular) vʳ - ln(1 + v³).
twice = substitute([a - b for a, b in zip(triangular, ln_1v3)], v)  # Powers of h².
honeycomb_long = [twice[n//2]/2 if n % 2 == 0 else 0 for n in range(39)]

# Kagome from honeycomb. Replace each kagome triangle, with bonds v, by a star. The centres form
# a honeycomb lattice with one kagome spin on each bond. Summing over that spin gives a bond h²
# between the centres. There are three kagome spins for two centres.
kagome_long = [(a + b)*2/3 for a, b in zip(substitute(honeycomb_long, h2), ln_1v3)]

# Both routes give the same coefficients where they overlap.
assert honeycomb_long[:len(honeycomb)] == honeycomb and kagome_long[:len(kagome)] == kagome

series = {("hon_ising", "logz"): honeycomb, ("hon_ising", "triangle_logz"): honeycomb_long,
          ("kag_ising", "logz"): kagome, ("kag_ising", "triangle_logz"): kagome_long}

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
