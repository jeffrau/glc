"""Compare with Klein et al., Phys. Rev. B 43, 11249 (1991), Table III.

The table lists 15 a_k(m,n)/2ⁿ, where Eq. (1.7) is
    Γ_k = a_k(0,0) + Σ a_k(m,n) wᵐ dⁿ,  w = v², v = tanh(J/kT),
for the hypercubic lattice in d dimensions. With G_ij = <S_i S_j> and G_ijkl = <S_i S_j S_k S_l>,
Eqs. (1.6), (3.1) and (3.2) are
    N Γ_2 = Σ [G_ij²]
    N Γ_3 = -4 Σ [G_ij G_jk G_ki]
    N Γ_4 = Σ [36 G_ij G_jk G_kl G_li - 12 (G_ijkl - G_ij G_kl) G_ij G_kl
               + G_ijkl² - G_ij² G_kl² - G_ik² G_jl² - G_il² G_jk²].
[...] is the average over the bond signs. The observables ea, third and fourth are Γ_2, Γ_3 and
Γ_4, followed by the power n of d. The column "power" is the power m of w.

A bond that is used at all is used at least twice after the average, which gives a factor w. So
Γ_3 and Γ_4 through w⁴ are sums over all connected clusters of up to four bonds.

Γ_2 goes further. Let A_ij = [G_ij²]. If two parts of a cluster share only site c, then
A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of A⁻¹, less one per site, is
then the sum over the two parts. So 1/Γ_2 - 1 on the lattice is a sum over clusters that cannot be
cut at a single site. Those with up to seven bonds fit in a bond, a square, two squares sharing an
edge or a cube. This gives all powers of d through w⁷. Beyond w⁷ it gives the four highest powers
of d. A larger cluster that cannot be cut has at least two bonds along each direction it extends in,
so with m ≥ 8 bonds its number on the lattice grows no faster than d to the power m/2 ≤ m - 4.
"""
import csv
import json
from fractions import Fraction
from itertools import product
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Substitute K = v + v³/3 + v⁵/5 + ... in a series in K = J/kT."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

# The dimension d as a variable, with exact coefficients.
d = Polynomial([Fraction(0), Fraction(1)])
squares = d*(d - 1)/2  # per site
cubes = d*(d - 1)*(d - 2)/6

# Γ_2 from the boxes.
size = {"bond": (2, 1), "square": (4, 4), "two squares": (6, 7), "cube": (8, 12)}  # sites, bonds
total = {}
for name, (N, bonds) in size.items():
    A = np.zeros((8, N, N), dtype=object)  # The first index is the power of w.
    A[0] = np.eye(N, dtype=int)
    for run in result[name]:
        # Z = 2^N cosh^bonds(K) z, where z is a polynomial in v: 1 plus a term ±v^l for each closed
        # graph of l bonds. The numerator of <S_i S_j> = n_ij/z is one too. On the cube the
        # degrees are at most 8 and 9, so the series through K⁹ gives both in full.
        log_z = [N*c for c in in_v(run["log Z"])]
        for n in range(2, 10, 2):
            log_z[n] -= Fraction(bonds, n)  # log cosh K = v²/2 + v⁴/4 + ...
        z = [Fraction(1)]
        for n in range(1, 10):
            z.append(sum(k*log_z[k]*z[n-k] for k in range(1, n+1))/n)
        one_over_z = [Fraction(1)]
        for n in range(1, 15):
            one_over_z.append(-sum(z[k]*one_over_z[n-k] for k in range(1, min(n, 9)+1)))

        for i, j, correlation in run["correlations"]:
            numerator = np.convolve(z, in_v(correlation))[:10]
            G = np.convolve(numerator, one_over_z)[:15]
            A[:, i, j] += np.convolve(G, G)[:15:2]/len(result[name])
            A[:, j, i] = A[:, i, j]

    # Solve A u = (1, 1, ..., 1) in powers of w. The sum of u is the sum of all elements of A⁻¹.
    # Its w⁰ term is the number of sites, which is left out.
    u = [np.ones(N, dtype=int)]
    for n in range(1, 8):
        u.append(-sum(A[k] @ u[n-k] for k in range(1, n+1)))
    total[name] = np.array([0] + [u[n].sum() for n in range(1, 8)])

# Subtract from each box the smaller ones it contains.
bond = total["bond"]
square = total["square"] - 4*bond
two_squares = total["two squares"] - 7*bond - 2*square
cube = total["cube"] - 12*bond - 6*square
inverse = [d*bond[n] + squares*(square[n] + 2*two_squares[n]) + cubes*cube[n] for n in range(8)]
gamma_2 = [Polynomial([Fraction(1)])]
for n in range(1, 16):
    gamma_2.append(-sum(inverse[k]*gamma_2[n-k] for k in range(1, min(n, 7)+1)))

# Γ_3 and Γ_4 from the clusters of up to four bonds: the number of each per site, with q = 2d
# neighbours, and the smaller clusters inside it.
q = 2*d
clusters = {
    "bond": (d, {}),
    "chain 2": (q*(q-1)/2, {"bond": 2}),
    "chain 3": (q*(q-1)**2/2, {"bond": 3, "chain 2": 2}),
    "star 3": (q*(q-1)*(q-2)/6, {"bond": 3, "chain 2": 3}),
    # Without the chains that close to a square, one from each of its four corners.
    "chain 4": (q*(q-1)**3/2 - 4*squares, {"bond": 4, "chain 2": 3, "chain 3": 2}),
    "branched": (q*(q-1)*(q-2)/2*(q-1), {"bond": 4, "chain 2": 4, "chain 3": 2, "star 3": 1}),
    "star 4": (q*(q-1)*(q-2)*(q-3)/24, {"bond": 4, "chain 2": 6, "star 3": 4}),
    "square": (squares, {"bond": 4, "chain 2": 4, "chain 3": 4}),
}

def multiply(*factors):
    """Product of series in v, through v⁸ = w⁴."""
    out = factors[0]
    for a in factors[1:]:
        out = np.convolve(out, a)[:9]
    return out

one = np.array([1] + [0]*8, dtype=object)
weight = {}
for name, (count, inside) in clusters.items():
    N = 1 + max(j for _, j, _ in result[name][0]["correlations"])
    gamma = np.zeros((2, 9), dtype=object)  # N Γ_3 and N Γ_4 by power of v
    for run in result[name]:
        G = {(i, i): one for i in range(N)}
        for i, j, correlation in run["correlations"]:
            G[i, j] = G[j, i] = np.array(in_v(correlation)[:9])

        for i, j, k in product(range(N), repeat=3):
            gamma[0] -= 4*multiply(G[i, j], G[j, k], G[k, i])
        for i, j, k, l in product(range(N), repeat=4):
            odd = [s for s in range(N) if [i, j, k, l].count(s) % 2]  # S² = 1
            if not odd:
                G_ijkl = one
            elif len(odd) == 2:
                G_ijkl = G[tuple(odd)]
            elif name == "square":
                # Only bond 2-3 can be negative. Then S_0 S_1 S_2 S_3 has the same average as S_0 S_3:
                # (v_01 v_23 + v_02 v_13)/z and (v_01 v_13 + v_02 v_23)/z.
                G_ijkl = G[0, 3]
            else:
                # On a tree G_ij = v^distance, and the four spins pair up along the two shortest
                # paths. That is the product that starts at the lowest power of v.
                a, b, c, e = odd
                G_ijkl = max([multiply(G[a, b], G[c, e]), multiply(G[a, c], G[b, e]),
                              multiply(G[a, e], G[b, c])], key=tuple)
            pairs = multiply(G[i, j], G[k, l])
            # The last three terms of N Γ_4 have the same sum.
            gamma[1] += (36*multiply(pairs, G[j, k], G[l, i]) - 12*multiply(G_ijkl - pairs, pairs)
                         + multiply(G_ijkl, G_ijkl) - 3*multiply(pairs, pairs))
    gamma = gamma/Fraction(len(result[name]))
    gamma[:, 0] -= [-4*N, 34*N]  # N free spins give -4N and (36 + 1 - 3)N
    weight[name] = gamma - sum(n*weight[smaller] for smaller, n in inside.items())

# Collect the coefficients of wᵐ dⁿ, normalized as in the table.
series = {}
for m in range(1, 16):
    for n, c in enumerate(gamma_2[m].coef):
        if m <= 7 or n >= m - 3:
            series[f"ea{n}", m] = 15*c/2**n
for m in range(1, 5):
    for k, name in enumerate(["third", "fourth"]):
        on_lattice = sum(count*weight[cluster][k, 2*m] for cluster, (count, _) in clusters.items())
        for n, c in enumerate(on_lattice.coef):
            series[f"{name}{n}", m] = 15*c/2**n

for row in reference:
    calculated = series[row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
