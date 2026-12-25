"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 3.

Series in K = J/T, from GLC:
  chi              Table 3.8 for the plane rotator (sq_rot, sc_rot), Eq. (3.32) for the Ising
                   model (tri). T times the susceptibility, Σ_j <µ_i·µ_j>.
  logz             Eq. (3.23), log Z per site
From the plane rotator series through K¹², as in the book:
  ratio_...        Fig. 3.2, ratios of successive coefficients at x = 1/n
  critical, exponent   Table 3.9, K_c and γ from the [m/m] Padé approximant to d ln χ/dK.
                   It uses the series through K^(2m+1), the number in the column "power".
  secondK, sigma   Table 3.10, K_c and σ from the [5/5] approximant of Eq. (3.42)
The figure and the two tables continue with a series to K²¹ that the book takes from elsewhere.

Table 3.6 lists parts of the book's graph sums on the square lattice, the self-fields G and vertex
functions M. The lowest terms need only a single rotator, whose log Z in a field comes from GLC,
and its four neighbours:
  Gx, Gxx ...      lowest term of G2(x), G4(xx) ...
  Mx, Mxx ...      M2(x), M4(xx) ... through K²
The K² term of M6(xxy) is -33/16. The book prints -333/16. Rotating the spins shows that M6(xxy)
is one fifth of M6(xxx), which the book gives as 5/4 - 165/16 K².
"""
import csv
import json
from fractions import Fraction
from math import comb, factorial
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

single_spin = [Fraction(c) for c in result.pop("single spin")]
values = {}
for name, series in result.items():
    # A rotator has two equal components and the field in GLC is along one of them.
    components = 1 if name == "tri" else 2
    for n, c in enumerate(series["chi"]):
        values[name, "chi", n] = components*Fraction(c)
    for n, c in enumerate(series["logz"]):  # without the constant log 2
        values[name, "logz", n] = Fraction(c)

def log_derivative(f):
    """Series of d ln f/dK."""
    d = []
    for n in range(len(f) - 1):
        d.append(((n+1)*f[n+1] - sum(f[n-i]*d[i] for i in range(n))) / f[0])
    return d

def pole(d, m):
    """First positive pole with a negative residue of the [m/m] Padé approximant to the series d.

    γ/(K_c - K) has the residue -γ, and γ is positive if χ diverges. The [4/4] approximant for
    the square lattice also has a pole at 0.585 with a positive residue, almost cancelled by a zero.
    The book does not say which pole it takes.
    """
    c = np.array(d, dtype=float)
    equations = [[c[i-j] for j in range(1, m+1)] for i in range(m+1, 2*m+1)]
    q = np.r_[1, np.linalg.solve(equations, -c[m+1:2*m+1])]
    numerator, denominator = Polynomial(np.convolve(q, c)[:m+1]), Polynomial(q)
    for z in denominator.roots():  # sorted
        residue = numerator(z)/denominator.deriv()(z)
        if z.imag == 0 and z.real > 0 and residue.real < 0:
            return z.real, residue.real

for name, orders in [("sq_rot", [3, 4, 5]), ("sc_rot", [4, 5])]:
    chi = [values[name, "chi", n] for n in range(13)]
    for n in range(1, 13):
        values[name, "ratio_" + name, n] = chi[n]/chi[n-1]
    d = log_derivative(chi)
    for m in orders:
        K, residue = pole(d, m)
        values[name, "critical", 2*m+1] = K
        values[name, "exponent", 2*m+1] = -residue
    if name == "sq_rot":
        K, residue = pole(log_derivative(d), 5)
        values[name, "secondK", 12] = K
        values[name, "sigma", 12] = -residue - 1

def bare(i, j):
    """Bare vertex M⁰: derivative of log Z at h = 0, 2i times in h_x and 2j times in h_y.

    log Z of a rotator depends on h² = h_x² + h_y² only. This picks out h_x²ⁱ h_y²ʲ.
    """
    return single_spin[2*(i+j)]*comb(i+j, j)*factorial(2*i)*factorial(2*j)

# Lowest term of G: 2(i+j) parallel bonds to one of the four neighbours, Eq. (3.36).
for i, j in [(1, 0), (2, 0), (3, 0), (2, 1)]:
    lines = 2*(i+j)
    values["sq_rot", "G" + "x"*i + "y"*j, lines] = 4*bare(i, j)/factorial(lines)
# Eq. (3.35) through K²: the bare vertex, and G2 attached to a vertex with two more lines.
for i, j in [(1, 0), (2, 0), (1, 1), (3, 0), (2, 1)]:
    name = "M" + "x"*i + "y"*j
    values["sq_rot", name, 0] = bare(i, j)
    values["sq_rot", name, 2] = (bare(i+1, j) + bare(i, j+1))*values["sq_rot", "Gx", 2]

for row in reference:
    n = int(row["power"]) if row["power"] else round(1/float(row["x"]))
    calculated = values[row["model"], row["observable"], n]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
