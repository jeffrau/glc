"""Compare with Fisch and Harris, Phys. Rev. B 41, 11305 (1990), Tables I, II, IV, V and VI.

m = 1, Ising ferromagnet, in powers of w = tanh(J/T):
  plainchi  Table VI, T χ_M = Σ_r <S_0 S_r>
  plainq    Table V, T χ_Q = Σ_r <S_0 S_r>²
m = 2, 3, 4, averaged over the random axes [...], in powers of u = J/(mT):
  graph     Table I, a_n in F = -T {(z/2) [ln cosh(J n_1·n_2/T)] + Σ a_n uⁿ}, Eq. (4)
  magnetic  Table II, m T χ_M = 1 + Σ_{r≠0} [n_0·n_r <S_0 S_r>], Eqs. (5) and (6)
  glass     Table IV, 1 + Σ_{r≠0} [<S_0 S_r>²]
Eqs. (8) and (9) would put 1/m in front of the last sum. The table has no such factor: its first
term, z m u², is z [(K n_0·n_1)²] with z neighbours. Eq. (4) prints cosh(J/T) without n_1·n_2.

A bond contributes t = tanh(K n_1·n_2) with K = J/T = m u. Let λ = [n_1·n_2 t]. Averaged over the
axes, a path of k bonds from 0 to r gives [n_0·n_r t_01 t_12 ...] = λᵏ, and a closed loop of k bonds
gives [t_12 t_23 ... t_k1] = m λᵏ (higher harmonics of the axes enter at u⁹). For the Ising model
both are wᵏ. So the Ising series count the paths and loops, and only graphs that use a bond twice,
or divide into loops in more than one way, need averages of their own.

Table I disagrees everywhere. On the fcc lattice only the sign differs. The table may list F/T: the
text expects negative a_n near a ferromagnetic transition, which does not fit the minus sign in
Eq. (4). The other columns are the calculated ones times -2 (sc, m = 2), -4 (d = 4, m = 2) and
-6 (both with m = 3). These factors are not explained.
"""
import csv
import json
from collections import Counter
from fractions import Fraction
from math import factorial, prod
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_w(series):
    """Substitute K = w + w³/3 + w⁵/5 + ... in a series in K."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return np.array(out)

def power(a, k):
    """aᵏ for a series in K, through K⁸."""
    out = a
    for _ in range(k-1):
        out = np.convolve(out, a)[:9]
    return out

neighbours = {"sq": 4, "sc": 6, "fcc": 12, "shc4": 8, "shc5": 10, "shc6": 12}
chi, loops, series = {}, {}, {}
for lattice, z in neighbours.items():
    ising = result["Ising"][lattice]
    chi[lattice] = in_w(ising["T chi"])
    series[lattice + "pure", "plainchi"] = chi[lattice]

    # ln Z without the bond terms (z/2) ln cosh K = (z/2) (w²/2 + w⁴/4 + ...).
    loops[lattice] = in_w(ising["log Z"])
    for n in range(2, len(loops[lattice]), 2):
        loops[lattice][n] -= Fraction(z, 2*n)

    if "correlations" in ising:
        d = z//2
        # At distance k, <S_0 S_r> starts at wᵏ. From k = 2 on, its square is complete two powers
        # beyond the order of <S_0 S_r> itself.
        last = len(ising["correlations"][0][1]) + 1
        # d(ln Z)/dK = d <S_0 S_1> for nearest neighbours.
        nearest = in_w([n*Fraction(c)/d for n, c in enumerate(ising["log Z"])][1:])
        overlap = z*np.convolve(nearest, nearest)[:last+1]
        overlap[0] = 1  # r = 0
        for r, correlation in ising["correlations"]:
            # Number of lattice vectors that are (±r_1, ±r_2, ...) in some order.
            equivalent = 2**(d - r.count(0)) * factorial(d) // prod(factorial(n) for n in Counter(r).values())
            g = np.append(in_w(correlation), [0, 0])
            overlap += equivalent * np.convolve(g, g)[:last+1]
        series[lattice + "pure", "plainq"] = overlap

# tanh K, from ln cosh K, the pair ln Z for m = 1.
log_cosh = [Fraction(c) for c in result["pair"]["1"]]
tanh = np.array([n*log_cosh[n] for n in range(1, 9)] + [0])

for m in (2, 3, 4):
    # Moments x[k] = [(n_1·n_2)ᵏ], from ln Z = ln Σ x[k] Kᵏ/k!.
    log_Z = [Fraction(c) for c in result["pair"][str(m)]]
    Z = [Fraction(1)]
    for n in range(1, 9):
        Z.append(sum(k*log_Z[k]*Z[n-k] for k in range(1, n+1))/n)
    x = np.array([factorial(k)*c for k, c in enumerate(Z)])
    lam = tanh*np.append(x[1:], 0)                # λ = [n_1·n_2 t]
    t_squared = np.convolve(tanh, tanh)[:9]*x     # [t²]
    to_u = np.array([m**k for k in range(9)])     # K = m u

    for lattice in ("sc", "fcc", "shc4", "shc5"):
        z, c, p = neighbours[lattice], chi[lattice], loops[lattice]
        girth = 3 if lattice == "fcc" else 4

        # Up to the shortest loop, c[k] is the number of paths of k bonds from a site.
        magnetic = sum(c[k]*power(lam, k) for k in range(1, girth+1))
        magnetic[0] = 1
        series[f"{lattice}axis{m}", "magnetic"] = (magnetic*to_u)[:girth+1]

        # <S_0 S_r>² is a sum over two paths. Either they coincide, or they are the two sides of a
        # loop of k = 3 or 4 bonds, with 0 and r any two of its sites and the paths in either order.
        glass = c[1]*t_squared + c[2]*power(t_squared, 2)
        glass[0] = 1
        for k in (3, 4):
            glass[k] += 2*k*(k-1) * p[k] * Fraction(1, m**(k-1))  # leading term of m λᵏ
        series[f"{lattice}axis{m}", "glass"] = (glass*to_u)[:5]

        # Free energy through u⁷. The logarithm of 1 + Σ (closed graphs) also has products of two
        # loops that share bonds. At these orders they are triangles and squares. Per site there are
        bonds = z//2
        around = 3*p[3]/bonds                               # triangles on each bond
        two_triangles = bonds * around*(around-1)/2         # pairs that share a bond
        # Two such triangles make a square with a diagonal. Each shares two bonds with the square.
        share_two = 2*two_triangles
        share_one = 4*p[4]*around - 2*share_two             # a square and a triangle on one bond
        # Paths of 1, 2, 2 and 2 bonds between two sites divide into a triangle and a square in
        # three ways. The logarithm counts this graph 1 - 3 times.
        four_paths = bonds * around*(around-1)*(around-2)/6

        # Undo them in the Ising series. This leaves the number of simple loops of 3 to 7 bonds.
        # The term p[3]/2 is the square of a single triangle.
        simple = p[:8].copy()
        simple[6] += p[3]/2 + two_triangles
        simple[7] += share_one + share_two + 2*four_paths
        graph = sum(m*simple[k]*power(lam, k) for k in range(3, 8))
        # Put them back with their averages over the axes, at leading order in K. For fixed axes at
        # its ends, a path of k bonds gives Kᵏ n_1·n_2/mᵏ⁻¹.
        # A triangle used twice gives [(n_1·n_2)² (n_2·n_3)² (n_3·n_1)²]. The average over n_3 leaves
        # [(n_1·n_2)² (1 + 2 (n_1·n_2)²)]/(m(m+2)).
        same = (x[2] + 2*x[4])/(m*(m + 2))
        graph[6] -= p[3]/2*same + two_triangles*x[4]/m**2
        graph[7] -= (share_one + 2*four_paths)*x[4]/m**3 + share_two*same/m
        series[f"{lattice}axis{m}", "graph"] = (graph*to_u)[:8]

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
