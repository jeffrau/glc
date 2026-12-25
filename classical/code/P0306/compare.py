"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 11.

Random-bond Ising model on the simple cubic lattice, with v = tanh βJ and μ = 2p - 1:
  pressure<m>     coefficients of μᵐ vⁿ in (1/N) ln Z - ln 2 - 3 ln cosh βJ, Eq. (11.8).
                  The row for μ⁴v⁴ is from Table 11.1.
  chi<m>          coefficients of μᵐ vⁿ in the uniform susceptibility χ, Eq. (11.9)
  path5           μ⁵v⁵ in Table 11.2, which lists half of χ
  glass           spin-glass susceptibility at p = 1/2 in powers of w = v², Eq. (11.11)
Ising model on the square lattice, in powers of v:
  logz            (1/N) ln Z - ln 2 - 2 ln cosh βJ, Eq. (11.14)
  rect<a><b>      ln Z of a×b spins without its powers of 2 and cosh βJ, Table 11.5
  weight<a><b>    what is left of it after subtracting smaller rectangles, Eq. (11.13)
Transverse-field Ising chain, in powers of λ:
  ring, open      ground-state energy of five sites, Eqs. (11.40) and (11.42)
  matrix<r>       <i|H|i+r> for one flipped spin in the open chain, Eq. (11.43)
  cos<r>          coefficient of cos(rk) in the excitation energy, Eq. (11.44)

The susceptibilities are Σ_j of the averages of <σ_0 σ_j> and <σ_0 σ_j>². Eq. (11.10) prints
1/N² for the latter, but the series (11.11) starts at 1 and needs 1/N.

Three terms are misprints. Eq. (11.8) has 3μ²v⁴, where Table 11.1 has 3μ⁴v⁴ for the four bonds
of a square. Eq. (11.9) has 353 μ⁵v⁵, but Table 11.2 gives twice 1767, or 3534. Eq. (11.44) has
-λ⁴ cos(4k), but the element -5λ⁴ of Eq. (11.43) occurs for both directions and gives -10.
"""
import csv
import json
from fractions import Fraction
from itertools import permutations, product
from math import prod
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

def in_v(coefficients):
    """Change a series in βJ to one in v, with βJ = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, n or 1) for n in range(len(coefficients))]
    total = [0]*len(K)
    for c in reversed(coefficients):  # Horner
        total = [sum(total[j]*K[n-j] for j in range(n+1)) for n in range(len(K))]
        total[0] += Fraction(c)
    return total

def positions(small, large=None):
    """Number of copies of a box in a larger box, or per site of the infinite lattice."""
    turned = set(permutations(small))
    if large is None:
        return len(turned)
    return sum(prod(max(0, b - a + 1) for a, b in zip(shape, large)) for shape in turned)

def weights(boxes):
    """Subtract from each box what the smaller boxes in it give. Smaller boxes come first."""
    left = {}
    for box, value in boxes.items():
        left[box] = value - sum(positions(small, box)*w for small, w in left.items())
    return left

# Averages over the bonds. If two parts of a cluster share a single site k, the averages
# C_ij = <σ_i σ_j> between them are products C_ik C_kj, and C⁻¹ has no elements that join the
# parts. So 1/χ = Σ_j (C⁻¹)_0j needs only clusters that stay connected when any one site is
# removed (Sec. 2.5.2), and one with n bonds starts at vⁿ. Through v⁷ these are a single bond, a
# square, loops of six bonds and two squares with a common bond. All fit in the boxes solved
# here. The averages of <σ_i σ_j>² start at wⁿ and need only the bond and the square through w⁵.

def multiply(A, B):
    """Product of two series, where A[n, m] is the matrix multiplying vⁿ μᵐ."""
    C = np.zeros_like(A)
    for n, m in np.ndindex(A.shape[:2]):
        for k, l in np.ndindex(n+1, m+1):
            C[n, m] += A[k, l] @ B[n-k, m-l]
    return C

def inverse(C):
    """C⁻¹ for a series C that starts with the unit matrix, from C⁻¹ = 1 - (C - 1) C⁻¹."""
    one = np.zeros_like(C)
    one[0, 0] = np.eye(C.shape[2])
    D = one
    for _ in range(len(C)):
        D = one - multiply(C - one, D)
    return D

def susceptibility(averages):
    """χ from the averaged matrices C of all boxes."""
    # The 1 in C⁻¹ belongs to single sites.
    boxes = {box: inverse(C).sum(axis=(2, 3)) for box, C in averages.items()}
    for box, value in boxes.items():
        value[0, 0] -= prod(box)
    one_over_chi = sum(positions(box)*w for box, w in weights(boxes).items())
    one_over_chi[0, 0] += 1
    return inverse(one_over_chi[:, :, None, None])[:, :, 0, 0]

def probability(bonds, negative):
    """Coefficients of μᵐ in the probability of one choice of signs, given the numbers of bonds."""
    p, q = np.polynomial.Polynomial([1/2, 1/2]), np.polynomial.Polynomial([1/2, -1/2])
    return (p**(bonds - negative) * q**negative).coef  # p = (1 + μ)/2 and q = 1 - p

# The numbers below are integers or multiples of 2⁻¹², which floating point holds exactly.
uniform, glass = {}, {}
for run in result["correlations"]:
    box, bonds = tuple(run["shape"]), run["bonds"]
    N = prod(box)
    C = np.zeros((8, N, N))
    C[0] = np.eye(N)
    for i, j, coefficients in run["series"]:
        C[:, i, j] = C[:, j, i] = in_v(coefficients)[:8]
    # Reversing the spins with g_i = -1 gives all other signs of the bonds.
    average = uniform.setdefault(box, np.zeros((8, 8, N, N)))
    for g in product([1, -1], repeat=N-1):
        g = np.array([1, *g])
        negative = sum(sign*g[i]*g[j] < 0 for i, j, sign in bonds)
        for m, c in enumerate(probability(len(bonds), negative)[:8]):  # vⁿ comes with μⁿ at most
            average[:, m] += c * C * np.outer(g, g)

    # At p = 1/2 all signs have the same probability, and the squares do not depend on g.
    if N <= 4:
        average = glass.setdefault(box, np.zeros((6, 1, N, N)))
        choices = 2**(len(bonds) - N + 1)
        average[0, 0] += np.eye(N)/choices
        for i, j, coefficients in run["series"]:
            c = np.array(in_v(coefficients), dtype=float)
            average[:, 0, i, j] += np.convolve(c, c)[:11:2]/choices  # even powers of v
            average[:, 0, j, i] = average[:, 0, i, j]

chi = susceptibility(uniform)
for m in range(8):
    series["sc", f"chi{m}"] = chi[:, m]
series["sc", "path5"] = chi[:, 5]/2
series["sc", "glass"] = susceptibility(glass)[:, 0]

def pressure(coefficients, bonds):
    """ln Z in v, without ln cosh βJ = v²/2 + v⁴/4 + v⁶/6 + ... for each bond."""
    return np.array([c - (Fraction(bonds, n) if n > 0 and n % 2 == 0 else 0)
                     for n, c in enumerate(in_v(coefficients))])

series["sq", "logz"] = pressure(result["square"], 2)
rectangles = {(a, b): pressure(log_Z, 2*a*b - a - b) for (a, b), log_Z in result["rectangles"]}
for (a, b), left in weights(rectangles).items():
    series["sq", f"rect{a}{b}"] = rectangles[a, b]
    series["sq", f"weight{a}{b}"] = left

# Simple cubic pressure. Here ln Z = ln(1 + Σ P), where each P is a product of closed loops that
# uses a bond at most once. Its average is μⁿvⁿ for n bonds. Through v¹⁰ a bond occurs twice only
# in -(Σ P)²/2, for two squares or for a square and a loop of six, and then gives v² for either
# sign. All such pairs fit in the boxes solved here, which give every term μᵐvⁿ with m < n.
averages = {}
for run in result["log_partition"]:
    box = tuple(run["shape"])
    i, j, signs = np.array(run["bonds"]).T
    # Reversing spins does not change ln Z. Add the probabilities of all signs related by it.
    g = np.array([(1, *others) for others in product([1, -1], repeat=prod(box)-1)])
    negative = np.sum(signs*g[:, i]*g[:, j] < 0, axis=1)
    total = sum(count*probability(len(signs), k) for k, count in enumerate(np.bincount(negative)))
    total = [Fraction(c) for c in total[:11]]
    average = averages.setdefault(box, np.zeros((11, 11), dtype=object))  # of μᵐ vⁿ
    average[:len(total)] += np.outer(total, pressure(run["series"], len(signs)))
polynomial = sum(positions(box)*w for box, w in weights(averages).items())
# The rest has m = n. It is what is missing from the lattice with all bonds positive, μ = 1.
for n, c in enumerate(pressure(result["simple cubic"], 3)):
    polynomial[n, n] = c - sum(polynomial[:n, n])
for m in range(11):
    series["sc", f"pressure{m}"] = polynomial[m]

# Transverse-field chain. GLC was not given the constant 1/4 per site.
chain = {name: [Fraction(c) for c in result[name]["energy"]] for name in ("ring", "open")}
for name, energy in chain.items():
    energy[0] += Fraction(5, 4)
    series["tf", name] = energy
hopping = {name: {(i, j, r): [Fraction(c) for c in t] for i, j, r, t in result[name]["hopping"]}
           for name in ("open", "infinite")}
# The sites in Eq. (11.43), counted from 0. GLC's hopping has the ground-state energy subtracted.
for i, j in [(2, 2), (1, 2), (1, 3), (0, 3), (0, 4)]:
    t = hopping["open"][i, j, 0]
    series["tf", f"matrix{j-i}"] = [a + b for a, b in zip(t, chain["open"])] if i == j else t
for r in range(5):  # cos(rk) has a hop by r and one by -r
    series["tf", f"cos{r}"] = [(2 if r else 1)*c for c in hopping["infinite"][0, 0, r]]

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
