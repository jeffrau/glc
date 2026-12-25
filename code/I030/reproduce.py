"""Zheng, Oitmaa and Hamer, Phys. Rev. B 52, 10278 (1995), Appendix. The t expansion.

Spin-1/2 antiferromagnet on the square lattice, after a rotation of one sublattice, Eq. (3.2),
    H = -Σ_<lm> [Sᶻ_l Sᶻ_m - (x/2)(S⁺_l S⁺_m + S⁻_l S⁻_m)].
|0> has all spins up (the Néel state) and |1> is the sum of all states with one spin down. The
paper only says that |1> has one spin down. Its R_3 = 4 + 2x² belongs to this sum. A single
state with the reversed spin on a fixed site would give 4 - x².
The moments are the coefficients of (-t)ⁿ/n! in, per site, Eqs. (2.4), (2.8) and (2.11),
    E(t) = <0|H exp(-tH)|0> / <0|exp(-tH)|0>              I_{n+1},
    M(t) = <0|exp(-tH/2) Sᶻ exp(-tH/2)|0> / <0|exp(-tH)|0>  M_{n+1},
    R(t) = <1|exp(-tH)|1> / <0|exp(-tH)|0>                R_{n+1}.

GLC gives the matrix elements of exp(-tH) for one open cluster, as thermal averages at β = t:
the average of |s><0| is <0|exp(-tH)|s>/Z. The value per site of the lattice is a sum over all
connected clusters. A cluster counts with its own value minus the counts of all smaller
connected clusters inside it. The first six moments need clusters of up to six sites. GLC has no
expansion in t about a given state, so the clusters are listed and summed in this script.
"""
import json
from functools import cache
from itertools import combinations, permutations
from math import factorial
import numpy as np
import glc

orders = 6

def corner(sites):
    """Move a cluster so that its smallest coordinates are zero."""
    x0, y0 = min(x for x, y in sites), min(y for x, y in sites)
    return tuple(sorted((x - x0, y - y0) for x, y in sites))

# All connected clusters of up to six sites, one for each set of translated copies.
clusters = [{((0, 0),)}]
for n in range(2, orders + 1):
    clusters.append({corner({*sites, (x + dx, y + dy)}) for sites in clusters[-1] for x, y in sites
                     for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)] if (x + dx, y + dy) not in sites})

@cache
def graph(sites):
    """Bonds of a cluster, with the sites numbered so that equal graphs give equal lists."""
    bonds = [(a, b) for a, b in combinations(sites, 2) if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
    return min(tuple(sorted(tuple(sorted((p.index(a), p.index(b)))) for a, b in bonds))
               for p in permutations(sites))

def on_site(operator, i, n):
    return np.kron(np.kron(np.eye(2**i), operator), np.eye(2**(n-1-i)))

@cache
def cluster_values(n, bonds, x):
    """Coefficients of 1, t, t², ... in E(t), M(t) and R(t) for one open cluster of n sites."""
    Sz = [on_site(np.diag([1/2, -1/2]), i, n) for i in range(n)]
    Sp = [on_site(np.array([[0, 1], [0, 0]]), i, n) for i in range(n)]
    H = np.zeros((2**n, 2**n))
    for l, m in bonds:
        H -= Sz[l] @ Sz[m] - x/2*(Sp[l] @ Sp[m] + Sp[l].T @ Sp[m].T)
    magnetization = np.diag(sum(Sz))

    # The state |0> is number 0. H reverses spins in pairs, so only states with an even
    # number of down spins mix with it.
    unit = np.eye(2**n)
    even = [s for s in range(2**n) if (n/2 - magnetization[s]) % 2 == 0]
    operators = {str(s): (np.outer(unit[s], unit[0]) + np.outer(unit[0], unit[s]))/2 for s in even}
    one_down = sum(Sp).T @ unit[0]
    operators["R"] = np.outer(one_down, one_down)

    model = glc.model()
    block = model.add_local(H.tolist(), {name: op.tolist() for name, op in operators.items()})
    # Averages through t⁵ need order 6 in log Z. High powers of H lose digits in double precision.
    calc = glc.high_temperature(model, order=orders, arithmetic="quad")
    calc.add_expectation({name: glc.operator(block, name) for name in operators})
    result = calc.run()
    amplitude = {name: result.expectation(name, per="cell") for name in operators}

    E = sum(H[0, s]*amplitude[str(s)] for s in even) / amplitude["0"]
    R = amplitude["R"] / amplitude["0"]
    half = {s: glc.Series([c/2**k for k, c in enumerate(amplitude[str(s)].coefficients)])
            for s in even}  # at t/2
    M = (sum(magnetization[s]*half[s]*half[s] for s in even)
         / sum(half[s]*half[s] for s in even))
    return np.array([series.coefficients for series in (E, M, R)])

@cache
def contribution(sites, x):
    n = len(sites)
    value = cluster_values(n, graph(sites), x).copy()
    for k in range(1, n):
        for inside in combinations(sites, k):
            if corner(inside) in clusters[k-1]:  # connected
                value -= contribution(corner(inside), x)
    return value

data = {}
for x in [0.5, 1, 1.5, -0.75]:  # The moments are polynomials in x, compared at four points.
    total = sum(contribution(sites, x) for same_size in clusters for sites in same_size)
    moments = [[(-1)**n * factorial(n) * c for n, c in enumerate(series)] for series in total.tolist()]
    data[x] = dict(zip("IMR", moments))

with open("result.json", "w") as f:
    json.dump(data, f)
