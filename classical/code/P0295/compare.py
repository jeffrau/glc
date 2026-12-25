"""Compare with Daboul, Chang and Aharony, arXiv:cond-mat/0408167 (2004), Tables 1-4.

The tables list the coefficients of xⁿ dᵖ, x = (J/kT)², in the susceptibility, Eq. (3),
    χ_EA = (1/N) Σ_ij [<S_i S_j>²],
on the d-dimensional hypercubic lattice, where [...] is the average over the random bonds.

From clusters to the lattice. Let A_ij = [<S_i S_j>²]. If two parts of a cluster share only site c,
then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of A⁻¹, less one per
site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over clusters that
cannot be cut at a single site. Each of their bonds enters <S_i S_j>² through t = tanh(J_ij/kT) at
least twice, so a cluster of b bonds starts at x^b. Those with up to seven bonds fit in a bond, a
square, two squares sharing an edge or a cube, which gives all coefficients through x⁷.

Apart from the single bond, a cluster of b bonds that cannot be cut uses at most b/2 directions. So
the terms xⁿ dᵖ of 1/χ with n ≥ 8, which are left out here, have p ≤ n/2. They enter χ only at
p ≤ n - 4, and the four highest powers of d at each order beyond x⁷ are complete.

Table 1 has exact fractions. The authors calculated parts of Tables 2-4 in floating-point arithmetic
(p. 19), and many of the last digits printed there differ.
"""
import csv
import json
from fractions import Fraction
from itertools import combinations_with_replacement
from math import factorial, prod
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Substitute K = v + v³/3 + v⁵/5 + ..., v = tanh K, in a series in K = J/kT."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

def graphs(cluster):
    """The terms of z and n_ij in <S_i S_j> = n_ij/z, as {(i, j): {bonds: coefficient}} with (0, 0) for z.

    Z = 2^N Π cosh(J_ij/kT) z. Each term of z is a product of t over the bonds of a graph in which
    every site has an even number of bonds. In n_ij sites i and j have an odd number. A set of
    bonds is a number whose binary digits tell which bonds are in it.
    """
    N, tree, others = cluster["sites"], cluster["tree"], cluster["others"]
    bonds = tree + others
    polynomials = []
    for run in cluster["runs"]:
        log_z = [N*c for c in in_v(run["log Z"])]
        for n in range(2, 10, 2):
            log_z[n] -= Fraction(len(bonds), n)  # log cosh K = v²/2 + v⁴/4 + ...
        z = [Fraction(1)]
        for n in range(1, 10):
            z.append(sum(k*log_z[k]*z[n-k] for k in range(1, n+1))/n)
        # On the cube z and n_ij have degrees up to 8 and 9 in v, so order 9 gives them in full.
        polynomials.append([z] + [np.convolve(z, in_v(c))[:10] for i, j, c in run["correlations"]])
    polynomials = np.array(polynomials)  # [run, pair, power of v]

    pairs = [(0, 0)] + [(i, j) for i, j, _ in cluster["runs"][0]["correlations"]]
    terms = {pair: {} for pair in pairs}
    for chosen in range(2**len(others)):
        in_graph = [b for b in range(len(others)) if chosen >> b & 1]
        # Averaging with the signs of the chosen bonds leaves the graph that has exactly these of the others.
        signs = [prod(run["signs"][b] for b in in_graph) for run in cluster["runs"]]
        average = np.tensordot(signs, polynomials, 1)/len(signs)
        for pair, polynomial in zip(pairs, average):
            graph = [others[b] for b in in_graph]
            odd = {pair[0]} ^ {pair[1]}
            for bond in graph:
                odd ^= set(bond)
            # The bonds of the tree follow, starting from the last site.
            for bond in reversed(tree):
                if bond[1] in odd:
                    graph.append(bond)
                    odd ^= set(bond)
            terms[pair][sum(1 << bonds.index(bond) for bond in graph)] = polynomial[len(graph)]
    return terms

def inverse_sum(cluster):
    """Sum of the elements of A⁻¹, less one per site, as an array [n, k].

    Through x⁷ each bond enters <S_i S_j>² with t² or t⁴. The element [n, k] is the coefficient
    of [t²]^(n-2k) [t⁴]^k.
    """
    terms, N = graphs(cluster), cluster["sites"]
    loops = {bonds: c for bonds, c in terms.pop((0, 0)).items() if bonds}
    A = np.zeros((8, 4, N, N), dtype=object)
    A[0, 0] = np.eye(N, dtype=int)
    # <S_i S_j>² = n_ij² (1 + L)⁻² = n_ij² Σ_l (-1)^l (l + 1) L^l, where L is the sum over loops.
    # A loop has at least four bonds, so three are enough.
    for l in range(4):
        for chosen in combinations_with_replacement(loops, l):
            size = sum(bonds.bit_count() for bonds in chosen)
            orderings = factorial(l)//prod(factorial(chosen.count(bonds)) for bonds in set(chosen))
            factor = (-1)**l*(l + 1)*orderings*prod(loops[bonds] for bonds in chosen)
            unpaired = used = 0
            for bonds in chosen:
                unpaired ^= bonds
                used |= bonds
            for (i, j), numerator in terms.items():
                for first, c in numerator.items():
                    # The average is zero unless every bond occurs an even number of times.
                    second = first ^ unpaired
                    n = (size + first.bit_count() + second.bit_count())//2
                    if n <= 7:
                        k = n - (used | first | second).bit_count()  # Number of bonds used four times.
                        A[n, k, i, j] += factor*c*numerator[second]
                        A[n, k, j, i] = A[n, k, i, j]
    # Solve A u = (1, 1, ..., 1) order by order.
    u = np.zeros((8, 4, N), dtype=object)
    u[0, 0] = 1
    for n in range(1, 8):
        for m in range(1, n+1):
            for k in range(4):
                for l in range(4 - k):
                    u[n, k+l] -= A[m, k] @ u[n-m, l]
    total = u.sum(axis=2)
    total[0, 0] = 0
    return total

total = {name: inverse_sum(cluster) for name, cluster in result.items()}
# Subtract from each cluster the smaller ones it contains.
bond = total["bond"]
square = total["square"] - 4*bond
two_squares = total["two squares"] - 7*bond - 2*square
cube = total["cube"] - 12*bond - 6*square

# 1/χ - 1 as an array [n, k, p] for [t²]^(n-2k) [t⁴]^k dᵖ. The lattice has d bonds, C(d, 2) squares,
# 2 C(d, 2) pairs of squares in a line and C(d, 3) cubes per site.
B = np.zeros((8, 4, 4), dtype=object)
for weight, count in [(bond, [0, 1, 0, 0]),
                      (square + 2*two_squares, [0, Fraction(-1, 2), Fraction(1, 2), 0]),
                      (cube, [0, Fraction(1, 3), Fraction(-1, 2), Fraction(1, 6)])]:
    B += np.multiply.outer(weight, np.array(count, dtype=object))

# χ from χ = 1 - (1/χ - 1) χ, order by order.
chi = np.zeros((16, 8, 16), dtype=object)
chi[0, 0, 0] = 1
for n in range(1, 16):
    for m, k, p in zip(*np.nonzero(B)):
        if m <= n:
            chi[n, k:, p:] -= B[m, k, p]*chi[n-m, :8-k, :16-p]

# tanh²(z) and tanh⁴(z) in powers of z², from tanh' = 1 - tanh².
tanh = [Fraction(0), Fraction(1)]
for n in range(2, 31):
    tanh.append(-sum(tanh[j]*tanh[n-1-j] for j in range(n))/n)
tanh2 = np.convolve(tanh, tanh)[:31:2]
tanh4 = np.convolve(tanh2, tanh2)[:16]

# Averages of (J_ij/J)^(2k), p. 6. The strength J is the width of the Gaussian and the
# largest |J_ij| of the others.
moments = {"binary": lambda k: 1,
           "gaussian": lambda k: prod(range(1, 2*k, 2)),
           "uniform": lambda k: Fraction(1, 2*k + 1),
           "triangular": lambda k: Fraction(1, k + 1)}

series = {}
for name, moment in moments.items():
    t2 = np.array([c*moment(k) for k, c in enumerate(tanh2)])  # [t²] and [t⁴] in powers of x
    t4 = np.array([c*moment(k) for k, c in enumerate(tanh4)])
    a = np.zeros((16, 16), dtype=object)  # [n, p] for xⁿ dᵖ
    for n in range(16):
        for k in range(n//2 + 1):
            if chi[n, k].any():
                product = np.array([1] + [0]*15, dtype=object)
                for factor in [t2]*(n - 2*k) + [t4]*k:
                    product = np.convolve(product, factor)[:16]
                a += np.multiply.outer(product, chi[n, k])
    series[name] = a

for row in reference:
    n, p = int(row["power"]), int(row["observable"].removeprefix("dim"))
    calculated = series[row["model"]][n, p]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
