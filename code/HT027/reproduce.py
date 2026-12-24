"""Kagome susceptibility and heat capacity, Appendix D. Set J₁ = 1."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [0.5, sqrt(3)/2], coordinates="fractional")
for p in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(p)
# Only third neighbours across a hexagon carry Jd.
axes = [(-1, 1), (0, 1), (1, 0)]
diagonals = [b for b in glc.neighbours(cell, 3)
             if b.shift[:2] in (axes[b.a.index], tuple(-x for x in axes[b.a.index]))]
bonds = [glc.neighbours(cell), glc.neighbours(cell, 2), diagonals]

# Triangular interpolation grid, independent checks and higher-order axis cuts.
v = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6]
grid = [(v[i], v[n-i], 8) for n in range(9) for i in range(n+1)]
grid += [(2, 3, 8), (-3, 2, 8)] + [(x, 0, 9) for x in v[:11]]
grid += [(0, y, 9) for y in v[1:11]] + [(0, y, 10) for y in v] + [(0, 0, 13)]
data = []
for J2, Jd, order in grid:
    model = glc.model(cell, spin=0.5)
    for edges, J in zip(bonds, [1, J2, Jd]):
        if J:
            model.add_exchange(edges, J)
    # The mixed exchange grid exceeds the default cluster allowance.
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational",
                                limits=dict(max_clusters=4_500_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=6)  # Share each grid point across six workers.
    data.append(dict(J=[1, J2, Jd], order=order, chi=r.susceptibility("z").coefficients_text,
                     C=r.heat_capacity().coefficients_text))

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
