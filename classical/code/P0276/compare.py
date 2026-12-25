"""Compare with Rajan and Riseborough, Phys. Rev. B 27, 532 (1983), Tables I-IV.

Let x = tanh βJ on each bond, M_n = <xⁿ> averaged over P(J), and t = tanh βH. Eqs. (4)-(7) are
    -βF/N = ln 2 + A + B t² + C t⁴ + ...,
and Eq. (11) without its factor β² is the generalized Edwards-Anderson susceptibility
    E = (1/N) Σ_ijk [<S_i S_j><S_i S_k>], where [ ] is the average over P(J),
all expanded in products of the M_n. Tables I to IV have A, B, C and E, and the paper writes D
for the coefficients of E. They split each coefficient by the number i of dimensions that a graph
spans. reference.csv has the sums over i, with the binomials (d over i), for d = 2 to 6. For
example, b1x1x1x2 at power 5 is the coefficient of M₁³M₂ in B.

Seven printed entries disagree, and each appears here in every d ≥ i, in 18 rows in all.
    Table III, n = 5    M₁³M₂    i = 2     -368, calculated  -440
                                 i = 3    -1680, calculated -2064
                        M₁M₂²    i = 3      -96, calculated   -48
                        M₁⁵      i = 4   -26240, calculated -25472
                                 i = 5   -18640, calculated -16640
    Table IV, n = 5     M₁⁵      i = 2     1976, calculated   1776
              n = 6     M₁⁶      i = 6   332560, calculated 322560
With equal bonds E must be the square of the susceptibility 2B. For the two entries of Table IV
Table II then confirms the calculated values.

From boxes to the lattice. Take two parts of a graph that share only the site v. For i and j
on either side <S_i S_j> = <S_i S_v><S_v S_j>, and the two factors have independent bonds.
So the following quantities of the graph are the sums of those of its parts. For the lattice
they are sums over graphs without such a cut site.
    G⁻¹ - 1, with the matrix G_ij = [<S_i S_j>].
    Q⁻¹ - 1, with the matrix Q_ij = [<S_i S_j>²].
    U - 1,   with U = Σ_ijk s_i r_j r_k [<S_i S_j><S_i S_k>]. Here r and s are the row sums
             of G⁻¹ and Q⁻¹. U is the place where two correlations part.
    V - 4,   with V = Σ_ijkl r_i r_j r_k r_l [<S_i S_j S_k S_l>_c] + 6 U Q U.
             Where v separates the pairs ij and kl, the cumulant <...>_c is
             -2 <S_v S_i><S_v S_j><S_v S_k><S_v S_l>. The term 6 U Q U removes these.
U and V are per site, and Q in 6 U Q U is a row sum. Apart from a single bond, a graph without
a cut site that fills a box with sides L₁, L₂, ... has at least 2 Σ_a (L_a - 1) bonds, so a few
small boxes are enough.
"""
import csv
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import prod
import numpy as np

with open("result.json") as f:
    boxes = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))


class Polynomial(dict):
    """Σ coefficient × product of variables. {(0, 0, 3): 5} is 5 v₀² v₃."""
    def __add__(self, other):
        total = Polynomial(self)
        for factors, c in as_polynomial(other).items():
            total[factors] = total.get(factors, 0) + c
        return total

    def __mul__(self, other):
        total = Polynomial()
        for p, a in self.items():
            for q, b in as_polynomial(other).items():
                factors = tuple(sorted(p + q))
                total[factors] = total.get(factors, 0) + a*b
        return total

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return self*(-1)

    def __sub__(self, other):
        return self + as_polynomial(other)*(-1)

    def __rsub__(self, other):
        return -self + other

def as_polynomial(x):
    return x if isinstance(x, Polynomial) else Polynomial({(): x} if x else {})

# A series is an array over the total power of x. Its entries are polynomials, either in
# the variables x of the bonds or, after the average over P(J), in the moments M_n.

def one(length):
    return np.array([1] + [0]*(length - 1), dtype=object)

def multiply(*series):
    out = series[0]
    for s in series[1:]:
        length = min(len(out), len(s))
        out = np.convolve(out[:length], s[:length])[:length]
    return out

def inverse(series):
    """Inverse of a series of matrices that starts with 1."""
    out = [series[0]]
    for n in range(1, len(series)):
        out.append(-sum(series[m] @ out[n-m] for m in range(1, n + 1)))
    return np.array(out)

def average(series):
    """Average over P(J). A bond that occurs n times gives M_n."""
    out = np.zeros(len(series), dtype=object)
    for n, term in enumerate(series):
        for factors, c in as_polynomial(term).items():
            moments = tuple(sorted(Counter(factors).values()))
            out[n] = out[n] + Polynomial({moments: Fraction(c)})
    return out


# K_power[n] is Kⁿ as a series in x = tanh K, from K = x + x³/3 + x⁵/5 + ...
atanh = [1/n if n % 2 else 0 for n in range(11)]
K_power = [np.eye(11)[0]]
for n in range(1, 11):
    K_power.append(np.convolve(K_power[-1], atanh)[:11])
K_power = np.array(K_power)

def in_x(series):
    return np.array(series) @ K_power[:len(series), :len(series)]

def graphs(box, values, odd):
    """Write Z <S_i S_j ...> / (2ᴺ Π cosh K) as a polynomial in the x of the bonds.

    `values` has it as a series in x for each choice of signs, and `odd` lists the spins.
    With exp(K S_i S_j) = cosh K (1 + x S_i S_j) it is a sum over sets of bonds. An odd number
    of them meet at the listed spins and an even number at every other site. A set changes sign
    with each negative bond in it, which tells the sets apart.
    """
    fixed, free = [tuple(b) for b in box["fixed"]], [tuple(b) for b in box["free"]]
    out = np.zeros(len(values[0]), dtype=object)
    for used in product([0, 1], repeat=len(free)):
        # Keep only the sets that contain these free bonds and no others.
        signs = [prod(s for s, u in zip(run["signs"], used) if u) for run in box["runs"]]
        series = np.mean([sign*np.array(v) for sign, v in zip(signs, values)], axis=0).round()
        chosen = [b for b, u in zip(free, used) if u]
        # The number of bonds at each site then decides about its fixed bond, last site first.
        for bond in reversed(fixed):
            meets = sum(bond[1] in b for b in chosen) + (bond[1] in odd)
            if meets % 2:
                chosen.append(bond)
        for n, c in enumerate(series):
            if c:
                out[n] = out[n] + Polynomial({tuple(sorted(chosen)): int(c)})
    return out

# For each box, log Z and the additive quantities G⁻¹ - 1, Q⁻¹ - 1, U - 1 and V - 4, summed over sites.
totals = {"log Z": {}, "G": {}, "Q": {}, "U": {}, "V": {}}
for name, box in boxes.items():
    bonds = box["fixed"] + box["free"]
    N = 1 + max(j for i, j in bonds)
    pairs = list(combinations(range(N), 2))

    # Z / (2ᴺ Π cosh K), from log Z less N log 2 and log cosh K = x²/2 + x⁴/4 + ... for each bond.
    Z = []
    for run in box["runs"]:
        log_Z = in_x(run["log Z"])
        log_Z[0] = 0
        log_Z[2::2] -= len(bonds)/np.arange(2, len(log_Z), 2)
        z = [1]
        for n in range(1, len(log_Z)):
            z.append(sum(m*log_Z[m]*z[n-m] for m in range(1, n + 1))/n)
        Z.append(np.array(z))
    Z_graphs = graphs(box, Z, ())
    one_over_Z = inverse(Z_graphs[:, None, None])[:, 0, 0]

    # The average of log Z, from x d(log Z)/dx = x Z'/Z.
    order = len(Z_graphs)
    slope = average(multiply(np.arange(order)*Z_graphs, one_over_Z))
    totals["log Z"][name] = np.array([0] + [slope[n]*Fraction(1, n) for n in range(1, order)], dtype=object)
    if "pairs" not in box["runs"][0]:
        continue

    # Thermal averages of products of spins, as series in the x of the bonds.
    mean = {(): one(len(box["runs"][0]["pairs"][0]))}
    for index, pair in enumerate(pairs):
        values = [multiply(z, in_x(run["pairs"][index])) for z, run in zip(Z, box["runs"])]
        mean[pair] = multiply(graphs(box, values, pair), one_over_Z)
    if name == "22":
        values = [multiply(z, in_x(run["four"])) for z, run in zip(Z, box["runs"])]
        mean[0, 1, 2, 3] = multiply(graphs(box, values, (0, 1, 2, 3)), one_over_Z)

    def spins(*sites):
        """<S_i S_j ...>, where S_i² = 1."""
        return mean[tuple(i for i in range(N) if sites.count(i) % 2)]

    # Matrices as series: the first index is the power of x.
    G = np.array([[average(spins(i, j)) for j in range(N)] for i in range(N)]).transpose(2, 0, 1)
    G_inverse = inverse(G)
    totals["G"][name] = G_inverse.sum(axis=(1, 2)) - N*one(len(G_inverse))
    if name in ("24", "33"):
        continue  # Q and U are needed through x⁶, and here they start at x⁸.

    Q = np.array([[average(multiply(spins(i, j), spins(i, j)))[:7] for j in range(N)]
                  for i in range(N)]).transpose(2, 0, 1)
    Q_inverse = inverse(Q)
    totals["Q"][name] = Q_inverse.sum(axis=(1, 2)) - N*one(7)

    r, s = G_inverse.sum(axis=2), Q_inverse.sum(axis=2)
    U = sum(multiply(s[:, i], r[:, j], r[:, k], average(multiply(spins(i, j), spins(i, k))))
            for i, j, k in product(range(N), repeat=3))
    totals["U"][name] = U - N*one(7)

    if name in ("2", "22"):  # V is needed through x⁵. All sites of these boxes are equivalent.
        cumulant = sum(average(spins(0, j, k, l) - multiply(spins(0, j), spins(k, l))
                               - multiply(spins(0, k), spins(j, l)) - multiply(spins(0, l), spins(j, k)))
                       for j, k, l in product(range(N), repeat=3))
        V = (multiply(cumulant, r[:, 0], r[:, 0], r[:, 0], r[:, 0])[:6]
             + multiply(U, U, Q.sum(axis=2)[:, 0])[:6]*Fraction(6, N*N))
        totals["V"][name] = N*(V - 4*one(len(V)))

def orientations(box, d):
    """The distinct ways to place a box along the axes in d dimensions, as lists of sides."""
    return set(permutations([int(side) for side in box.ljust(d, "1")]))

def lattice(quantity, d, order):
    """The sum over boxes per lattice site, through the given power of x."""
    weights = {}
    for name, value in totals[quantity].items():
        if len(name) <= d and 2*sum(int(side) - 1 for side in name) <= order:
            weights[name] = value[:order+1]
            # Subtract the smaller boxes inside this one.
            for small in list(weights)[:-1]:
                places = sum(prod(max(0, int(L) - l + 1) for L, l in zip(name, sides))
                             for sides in orientations(small, len(name)))
                weights[name] = weights[name] - places*weights[small]
    return sum(len(orientations(name, d))*weight for name, weight in weights.items())

def reciprocal(series):
    return inverse(series[:, None, None])[:, 0, 0]

coefficients = {}
for d in range(2, 7):
    # The highest powers that the boxes above give.
    A = lattice("log Z", d, 10 if d == 2 else 6)
    for n in range(2, len(A), 2):  # log cosh K for the d bonds per site
        A[n] = A[n] + Polynomial({(n,): Fraction(d, n)})
    order = 8 if d == 2 else 7
    chi = reciprocal(lattice("G", d, order) + one(order + 1))  # Σ_j [<S_i S_j>]
    Q = reciprocal(lattice("Q", d, 6) + one(7))  # Σ_j [<S_i S_j>²]
    U = lattice("U", d, 6) + one(7)
    V = lattice("V", d, 5) + 4*one(6)
    E = multiply(Q, U, chi, chi)
    cumulant = multiply(V - 6*multiply(Q, U, U)[:6], chi, chi, chi, chi)

    # log Z = ... + χ (βH)²/2 + cumulant (βH)⁴/24, with βH = t + t³/3 + ...
    B = chi*Fraction(1, 2)
    C = cumulant*Fraction(1, 24) + chi[:6]*Fraction(1, 3)
    for letter, series in [("a", A), ("b", B), ("c", C), ("e", E)]:
        for n, term in enumerate(series):
            for moments, c in as_polynomial(term).items():
                coefficients[f"d{d}", letter + "x".join(map(str, moments)), n] = c

for row in reference:
    calculated = coefficients[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
