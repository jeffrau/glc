"""Aarão Reis and Riera, Phys. Rev. E 49, 2579 (1994), Tables I and II.

Ising ferromagnet on Sierpinski carpets,
    H = -J Σ_<ij> S_i S_j,  S_i = ±1.
A carpet starts from a square of b × b smaller squares with some of them removed. Every square that
is kept is replaced by the same pattern, again and again. The spins sit at the corners of the smallest
squares and the bonds are their sides, including the sides around the holes. The series are in
powers of K = βJ, and in v = tanh K in the paper.

An infinite carpet has no translations. compare.py builds its series from finite patches, made of one
to four tiles that meet at a corner. A tile is the pattern after one or two steps, L × L smallest
squares, with L larger than the order compared. For each patch GLC gives all <S_i S_j>, which are
summed here to
    Σ_ij <S_i S_j>  and  Σ_ij (r_i - r_j)² <S_i S_j>.
"""
import json
from itertools import product
import glc

# b, the rows and columns in which squares are removed, the steps for one tile, and the order.
# The paper goes to order 16.
carpets = {
    "c3": (3, [1], 2, 8),          # one hole
    "c5": (5, [2], 2, 6),          # one hole
    "c7s": (7, [1, 3, 5], 1, 6),   # nine separate holes, Fig. 1(a)
    "c7b": (7, [2, 3, 4], 1, 6),   # nine holes joined at the centre, Fig. 1(b)
}
patches = {
    "one tile": [(0, 0)],
    "side by side": [(0, 0), (1, 0)],
    "diagonal": [(0, 0), (1, 1)],
    "three": [(0, 0), (1, 0), (0, 1)],
    "four": [(0, 0), (1, 0), (0, 1), (1, 1)],
}
data = {}
for name, (b, holes, steps, order) in carpets.items():
    pattern = [(x, y) for x, y in product(range(b), repeat=2) if not (x in holes and y in holes)]
    tile = [(0, 0)]
    for _ in range(steps):
        tile = [(b*x + i, b*y + j) for x, y in tile for i, j in pattern]
    L = b**steps

    data[name] = {"b": b, "pattern": pattern, "patches": {}}
    for patch, places in patches.items():
        bonds = set()
        for (X, Y), (i, j) in product(places, tile):
            x, y = L*X + i, L*Y + j
            bonds |= {((x, y), (x+1, y)), ((x, y+1), (x+1, y+1)),
                      ((x, y), (x, y+1)), ((x+1, y), (x+1, y+1))}
        points = sorted({point for bond in bonds for point in bond})

        # The patch is one cell of a lattice with no bonds between cells.
        cell = glc.unit_cell([2*L+1, 0], [0, 2*L+1])
        site = {point: cell.add_site(list(point)) for point in points}
        model = glc.model(cell, spin=0.5)
        for p, q in sorted(bonds):
            # S_i = 2Sᶻ_i for a spin 1/2, so -K S_i S_j is -4K Sᶻ_i Sᶻ_j.
            model.add_exchange(site[p], site[q], [0, 0], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor({"S": glc.spin([0, 0, 2])})
        result = calc.run(threads=8)

        # Correlations of Σ_i S_i, Σ_i x_i S_i, Σ_i y_i S_i and Σ_i r_i² S_i, with r_i² = x_i² + y_i².
        xS = {("S", i): x for i, (x, y) in enumerate(points)}
        yS = {("S", i): y for i, (x, y) in enumerate(points)}
        rrS = {("S", i): x*x + y*y for i, (x, y) in enumerate(points)}
        SS, xx, yy, rr = [result.connected_correlation(A, B, [0, 0])
                          for A, B in (("S", "S"), (xS, xS), (yS, yS), ("S", rrS))]
        data[name]["patches"][patch] = {
            "chi": [str(c) for c in SS],
            # (r_i - r_j)² = r_i² + r_j² - 2 x_i x_j - 2 y_i y_j
            "mu": [str(2*r - 2*x - 2*y) for r, x, y in zip(rr, xx, yy)]}

with open("result.json", "w") as f:
    json.dump(data, f)
