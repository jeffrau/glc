"""Repetowicz, Grimm and Schreiber, arXiv:cond-mat/9901001 (1999), Tables 5 and 6.

The same values are in Tables 6 and 7 of the journal version, J. Phys. A 32, 4397 (1999).

Ising model with one spin on each vertex of a tiling and equal couplings along all edges, Eq. (2.1),
    E = -J Σ_<jk> σ_j σ_k,  σ = ±1.
The tables list the free energy of periodic approximants of the Penrose tiling (N = 11, 29, 76, 199,
521 and 1364 vertices in a cell) and of the Ammann-Beenker tiling (N = 7, 41, 239 and 1393) through
w¹⁸, w = tanh(J/kT). Here GLC gives log Z per vertex in powers of J/kT, to the orders listed below.
"""
import json
from itertools import combinations, product
import numpy as np
import glc
import glc.experimental as ex

def tiling(u, v):
    """Number of vertices and list of edges (vertex, vertex, displacement in cells) of a periodic tiling.

    The tiling is dual to a set of grids of parallel lines. Grid k consists of the lines
    u_k x + v_k y + s_k = integer, with u_k and v_k integers, so all grids repeat in the cell 0 ≤ x, y < 1.
    Each region between the lines is a vertex, labelled by the integer parts of u_k x + v_k y + s_k.
    Regions on the two sides of a line are joined by an edge. The four regions round a crossing
    of two lines form a rhombus.
    """
    # Without shifts s_k, more than two lines cross at some points. The paper does not say how this is
    # resolved. The Penrose tilings depend on the direction of the shift. This one reproduces Table 5.
    s = np.sqrt([2, 3, 5, 7, 11][:len(u)])
    s = 1e-4*(s - s.mean())

    # A step of one cell along x adds u to the label and a step along y adds v. One grid has v = 0
    # and one has u = 0. They tell which cell a region is in.
    along_x, along_y = np.flatnonzero(v == 0)[0], np.flatnonzero(u == 0)[0]
    vertices = {}
    def find(label):
        shift = np.array([label[along_x]//u[along_x], label[along_y]//v[along_y]])
        home = tuple(label - shift[0]*u - shift[1]*v)
        return vertices.setdefault(home, len(vertices)), shift

    edges = set()
    # The range of u_k x + v_k y in the cell limits which lines n of grid k cross it.
    lowest, highest = np.minimum(u, 0) + np.minimum(v, 0), np.maximum(u, 0) + np.maximum(v, 0)
    for i, j in combinations(range(len(u)), 2):
        if u[i]*v[j] == u[j]*v[i]:
            continue  # Parallel lines do not cross.
        for n in product(range(lowest[i], highest[i] + 1), range(lowest[j], highest[j] + 1)):
            x, y = np.linalg.solve([[u[i], v[i]], [u[j], v[j]]], n - s[[i, j]])
            if not (0 <= x < 1 and 0 <= y < 1):
                continue
            label = np.floor(u*x + v*y + s).astype(int)
            label[[i, j]] = n  # The region on the upper side of both lines.
            for line, other in [(i, j), (j, i)]:
                for side in (0, 1):  # The edges across this line, on the two sides of the other one.
                    above = label.copy()
                    above[other] -= side
                    below = above.copy()
                    below[line] -= 1
                    (a, shift_a), (b, shift_b) = find(above), find(below)
                    edges.add((a, b, tuple(int(d) for d in shift_b - shift_a)))
    return len(vertices), sorted(edges)

# Approximants m = 1, 2, ... and the order of the series for each.
orders = {"P": [14, 12, 12, 10, 8, 8], "A": [12, 10, 10, 8]}
data = {}
for family in orders:
    a, b = 1, 1
    for m, order in enumerate(orders[family], 1):
        if family == "P":
            # Penrose: proportional to sin(2πk/5) and sin(2π(k+1)/5), k = 0..4, with the golden
            # ratio replaced by a/b, the ratio of successive Fibonacci numbers.
            u, v = np.array([0, a, b, -b, -a]), np.array([a, b, -b, -a, 0])
            a, b = a + b, a
        else:
            # Ammann-Beenker: proportional to cos(πk/4) and sin(πk/4), k = 0..3, with √2 replaced by
            # a/b = 1, 3/2, 7/5, 17/12.
            u, v = np.array([a, b, 0, -b]), np.array([0, b, a, b])
            a, b = a + 2*b, a + b
        N, edges = tiling(u, v)

        # Only the connections matter, so the positions of the sites are arbitrary.
        cell = glc.unit_cell([N, 0], [0, 1])
        sites = [cell.add_site([i, 0]) for i in range(N)]
        model = glc.model(cell, spin=glc.classical_ising())
        for i, j, shift in edges:
            model.add_exchange(sites[i], sites[j], shift, -1)
        result = ex.renormalized_high_temperature(model, order=order, arithmetic="rational").run(threads=8)
        data[f"{family}{m}"] = {"N": N, "log Z": [str(c) for c in result.log_partition().coefficients]}

with open("result.json", "w") as f:
    json.dump(data, f)
