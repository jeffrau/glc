"""Hutak, Phys. Rev. B 112, 104405 (2025). Maple-leaf lattice antiferromagnet, spin 1/2.

    H = J Σ_<ij> S_i·S_j,  Eq. (1), with J = 1 on all nearest-neighbour bonds.
High-temperature series per spin for the heat capacity through β¹¹ and for the uniform
susceptibility through β¹⁰. Table I of the paper goes to β¹⁸.
"""
import json
from math import sqrt
import glc

# A triangular lattice with one site in seven removed. The vectors are those of the paper.
s = sqrt(3)
cell = glc.unit_cell([5/2, s/2], [1/2, 3*s/2])
for r in ([0, 0], [1, 0], [2, 0], [1/2, s/2], [3/2, s/2], [1, s]):
    cell.add_site(r)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# χ enters log Z as βχh²/2, so χ stops one order before the heat capacity. There are over 100,000 clusters.
# max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=11, symmetry=True, limits={"max_clusters": 5_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"C": result.heat_capacity().coefficients,
               "chi": result.susceptibility("Sz").coefficients}, f)
