"""Compare with Hellmund and Janke, Condens. Matter Phys. 8, 59 (2005), Figs. 3 and 5.

The figures plot r_n v_c with r_n = a_n/a_(n-1), where a_n is the coefficient of vⁿ in
    χ = (1/N) Σ_ij [(q<δ(s_i, s_j)> - 1)/(q - 1)],  Eq. (3).
[...] is the average over the dilution. The curves in reference.csv are
    pure       Ising, p = 0: r_n v_c with v_c = 0.21813 from the paper's Table 2
    strong     Ising, p = 0.75: r_n alone, as the caption says
    q2p25 ...  q = 2, p = 0.25 and so on: r_n divided by r_5, or by r_6 if r_5 lies outside the
               figure. The paper does not print these v_c, and they cancel in this quotient.

From clusters to the lattice. Let A_ij be the averaged correlation in χ. If two parts of a cluster
share only site c, then A_ij = A_ic A_cj for i and j in different parts. The sum of all elements of
A⁻¹, less one per site, is then the sum over the two parts. So 1/χ - 1 on the lattice is a sum over
clusters that cannot be cut at a single site. Each of their bonds gives at least one power of v.
Those with up to seven bonds are a bond, a square, a six-site ring and two squares sharing an edge.
"""
import csv
import json
from fractions import Fraction
from itertools import product
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def substitute(series, x):
    """Insert the power series x(v), which starts at v, in a series in x."""
    out = np.zeros(len(series))
    for c in reversed(series):
        out = np.convolve(out, x)[:len(series)]
        out[0] = float(Fraction(c))
    return out

def reciprocal(a):
    """1/a for a series that starts with 1."""
    out = [1]
    for n in range(1, len(a)):
        out.append(-sum(a[k]*out[n-k] for k in range(1, n+1)))
    return np.array(out)

def paths(i, j, bonds):
    """All ways from i to j along the bonds without visiting a site twice, as sets of bonds."""
    if i == j:
        return [set()]
    onward = [bond for bond in bonds if i not in bond]
    # The bond (i, k) leads to k = sum(bond) - i.
    return [{bond} | path for bond in bonds if i in bond
            for path in paths(sum(bond) - i, j, onward)]

def cluster_sum(q, p, N, bonds):
    """Sum of all elements of A⁻¹, less one per site, through v⁷."""
    # GLC gives <n_i n_j> - 1/q², where n_i is 1 if s_i is in state 0. That is (q-1)/q² times the
    # correlation in χ. With e^K = (1 + (q-1)v)/(1 - v), K = Σ_n [1 - (1-q)ⁿ] vⁿ/n.
    K = [0] + [(1 - (1-q)**n)/n for n in range(1, 8)]
    correlation = {name: {(i, j): q*q/(q-1) * substitute(c, K) for i, j, c in pairs}
                   for name, pairs in result[str(q)].items()}

    A = np.zeros((8, N, N))  # the first index is the power of v
    A[0] = np.eye(N)
    for present in product([True, False], repeat=len(bonds)):
        probability = np.prod([1-p if x else p for x in present])
        left = [bond for bond, x in zip(bonds, present) if x]
        for i in range(N):
            for j in range(i+1, N):
                routes = paths(i, j, left)
                if not routes:
                    continue
                if len(routes) > 2:  # Only the two squares with all seven bonds.
                    c = correlation["two squares"][i, j]
                else:
                    # Each bond outside a ring gives a factor v.
                    c = np.zeros(8)
                    c[len(set.intersection(*routes))] = 1
                    if len(routes) == 2:
                        ring = "square" if len(routes[0] ^ routes[1]) == 4 else "hexagon"
                        c = np.convolve(c, correlation[ring][0, len(routes[0] - routes[1])])[:8]
                A[:, i, j] += probability*c
                A[:, j, i] = A[:, i, j]

    # A u = (1, 1, ..., 1), order by order.
    u = [np.ones(N)]
    for n in range(1, 8):
        u.append(-sum(A[k] @ u[n-k] for k in range(1, n+1)))
    return np.array([0] + [x.sum() for x in u[1:]])

def ratios(q, p):
    """a_n/a_(n-1) for n = 1 to 7."""
    ring = [(i, (i+1) % 6) for i in range(6)]
    # Subtract from each cluster the smaller ones it contains.
    bond = cluster_sum(q, p, 2, [(0, 1)])
    square = cluster_sum(q, p, 4, [(0, 1), (1, 2), (2, 3), (3, 0)]) - 4*bond
    hexagon = cluster_sum(q, p, 6, ring) - 6*bond
    two_squares = cluster_sum(q, p, 6, ring + [(0, 3)]) - 7*bond - 2*square - hexagon
    # The simple cubic lattice has 3 bonds, 3 squares and 18 pairs of squares sharing an edge per
    # site. Its 22 six-site rings are the outlines of those pairs and four rings around each cube.
    chi = reciprocal(np.eye(8)[0] + 3*bond + 3*square + 22*hexagon + 18*two_squares)
    return dict(enumerate(chi[1:]/chi[:-1], 1))

calculated = {}
# The lattice series is in K/2 = atanh v = v + v³/3 + v⁵/5 + ...
atanh = [n % 2 / max(n, 1) for n in range(len(result["lattice"]))]
chi = substitute(result["lattice"], atanh)
calculated["ising", "pure"] = {n: chi[n]/chi[n-1] * 0.21813 for n in range(1, len(chi))}
calculated["ising", "strong"] = ratios(2, 0.75)
for model, q, p, first in [("ising", 2, 0.25, 5), ("ising", 2, 0.5, 5), ("potts", 4, 0, 6),
                           ("potts", 4, 0.25, 6), ("potts", 4, 0.5, 5), ("potts", 4, 0.6, 5)]:
    r = ratios(q, p)
    calculated[model, f"q{q}p{100*p:.0f}"] = {n: r[n]/r[first] for n in r}

for row in reference:
    n = round(1/float(row["x"]))  # the horizontal axis is 1/n
    value = calculated[row["model"], row["observable"]][n]
    residual = value - float(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
