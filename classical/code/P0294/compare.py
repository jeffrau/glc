"""Compare with Hellmund and Janke, Phys. Rev. E 67, 026118 (2003), Eq. (A1).

The paper prints 1/χ as a polynomial in v = (e^K - 1)/(e^K + 3), P = 1 - p and the binomials C(d, b),
with K = J/kT, for the susceptibility of Eq. (3),
    χ = (1/N) Σ_ij [<(4 δ(S_i, S_j) - 1)/3>],
where [...] is the average over the diluted bonds. In reference.csv "bin2" is C(d, 2), "occ4" is P⁴
and power is the power of v.

From clusters to the lattice. Let A_ij be the averaged correlation in χ. If two parts of a cluster
share only site c, then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of
A⁻¹, less one per site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over
clusters that cannot be cut at a single site. Those with up to seven bonds are a bond, a square, a
ring of six and two squares that share an edge.
"""
import csv
import json
from fractions import Fraction
from itertools import combinations
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# K = log(1 + 3v) - log(1 - v) in powers of v.
K = [0] + [(1 - (-3)**n)/n for n in range(1, 8)]

correlation = {}
for name, cluster in result.items():
    for i, j, c in cluster["correlations"]:
        in_v = np.zeros(8)
        for x in reversed(c):
            in_v = np.convolve(in_v, K)[:8]
            in_v[0] += x
        # GLC gives <n_i n_j> - 1/16, where n_i is 1 if site i is in one particular state of the four
        # and 0 otherwise. All states are equivalent, so the correlation in χ is 16/3 times this. Its
        # coefficients in v are integers, because a bond has weight proportional to 1 + v (4δ - 1).
        correlation[name, i, j] = np.array([round(16/3*x) for x in in_v])

# A chain of n bonds gives the product of n single bonds, because the bonds share only one site each.
chain = [np.array([1] + [0]*7)]
for n in range(1, 8):
    chain.append(np.convolve(chain[-1], correlation["bond", 0, 1])[:8])

def paths(i, j, bonds, visited=()):
    """All ways to go from i to j along the bonds without visiting a site twice, as sets of bonds."""
    if i == j:
        return [frozenset()]
    return [path | {bond} for bond in bonds if i in bond and not set(bond) & set(visited)
            for path in paths(sum(bond) - i, j, bonds, (*visited, i))]

def inverse_sum(name):
    """Sum of the elements of A⁻¹, less one per site, as an array [n, k] for vⁿ Pᵏ."""
    bonds = [tuple(bond) for bond in result[name]["bonds"]]
    N = result[name]["sites"]
    A = np.zeros((8, 8, N, N), dtype=int)
    A[0, 0] = np.eye(N, dtype=int)
    for occupied in range(1, len(bonds) + 1):
        for chosen in combinations(bonds, occupied):
            for i, j in combinations(range(N), 2):
                if occupied == len(bonds):
                    c = correlation[name, i, j]
                else:
                    # With a bond missing at most one ring is left, so there are at most two paths.
                    routes = paths(i, j, chosen)
                    c = np.zeros(8, dtype=int)
                    if len(routes) == 1:
                        c = chain[len(routes[0])]
                    elif len(routes) == 2:
                        # They share a chain of n bonds and go round the two sides of a ring.
                        n = len(routes[0] & routes[1])
                        ring = {4: "square", 6: "ring"}[len(routes[0] ^ routes[1])]
                        c = np.convolve(chain[n], correlation[ring, 0, len(routes[0]) - n])[:8]
                # The probability of this choice is P^occupied (1 - P)^empty.
                empty = len(bonds) - occupied
                for m in range(empty + 1):
                    A[:, occupied + m, i, j] += (-1)**m*comb(empty, m)*c
                    A[:, occupied + m, j, i] = A[:, occupied + m, i, j]
    # Solve A u = (1, 1, ..., 1) order by order.
    u = np.zeros((8, 8, N), dtype=int)
    u[0, 0] = 1
    for n in range(1, 8):
        for m in range(1, n + 1):
            for k in range(8):
                for l in range(8 - k):
                    u[n, k+l] -= A[m, k] @ u[n-m, l]
    total = u.sum(axis=2)
    total[0, 0] = 0
    return total

# Subtract from each cluster the smaller ones it contains.
bond = inverse_sum("bond")
square = inverse_sum("square") - 4*bond
ring = inverse_sum("ring") - 6*bond
two_squares = inverse_sum("two squares") - 7*bond - 2*square - ring

# Numbers per site for each choice of one, two or three directions. A plane has one square, two
# rings and two pairs of squares. A cube has 16 rings that use all three directions and 12 pairs of
# squares, one for each edge.
inverse_chi = {"bin1": bond, "bin2": square + 2*ring + 2*two_squares, "bin3": 16*ring + 12*two_squares}

for row in reference:
    calculated = int(inverse_chi[row["model"]][int(row["power"]), int(row["observable"].removeprefix("occ"))])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
