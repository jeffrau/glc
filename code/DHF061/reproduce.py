"""Yang and Kim, Phys. Rev. B 79, 224417 (2009). Dimer series on the kagome lattice without J4 links.

    H = J Σ_<ij> S_i·S_j,  spin 1/2,  J = 1,
on the lattice of Fig. 1(b). It consists of hexagons and triangles. Each corner of a hexagon is
linked to a corner of a triangle, and the triangles share no corner with each other.
A link that carries a dimer has strength 1 and every other link has strength λ. The ground-state
energy is expanded in λ about the product of dimer singlets, for
    vbs12, vbs36                      the two valence-bond patterns of Fig. 3, through λ⁵
    dimer, link, triangle, hexagon    the small groups of dimers in Figs. 2 and 4
"""
import json
from itertools import combinations
import glc

# One hexagon per cell, with corners h0 to h5 at 30°, 90°, ..., 330° and t_k next to h_k.
# With a1 at 0° and a2 at 60° joining neighbouring hexagons, the cell vectors are a1 and a1 + a2.
# Only the connections matter for the energy, so the spins get no positions.
cell = glc.unit_cell([1, 0], [0, 1])
h = [cell.add_site([0, 0]) for k in range(6)]
t = [cell.add_site([0, 0]) for k in range(6)]
lattice = glc.model(cell, spin=0.5)
for k in range(6):
    lattice.add_exchange(h[k], h[(k+1) % 6], [0, 0], 1)
    lattice.add_exchange(h[k], t[k], [0, 0], 1)
# The two triangles, as (k, cell) for each corner t_k. They join the hexagons at 0, a1, a2 and
# at 0, a2, a2 - a1.
triangles = [[(0, [0, 0]), (2, [1, 0]), (4, [-1, 1])],
             [(1, [0, 0]), (3, [-1, 1]), (5, [-2, 1])]]
for corners in triangles:
    for (i, a), (j, b) in combinations(corners, 2):
        lattice.add_exchange(t[i], t[j], [b[0] - a[0], b[1] - a[1]], 1)

data = {}

# VBS-12, Fig. 3(a). The dimers are the links between hexagons and triangles.
result = glc.local_product(lattice, blocks=[[h[k], t[k]] for k in range(6)], order=5).run()
data["vbs12"] = result.energy.coefficients  # per spin

# VBS-36, Fig. 3(b), has three hexagons per cell, at 0, a1 and 2 a1. A hexagon in cell (x, y) of
# the small lattice is of kind x mod 3. Kind 0 has dimers on all links that leave it. Kinds 1 and 2
# have them on the same three alternate sides. In each triangle a dimer joins the two corners that
# belong to kinds 1 and 2.
large, image = glc.supercell(lattice, [3, 1])
dimers = [[image(h[k], [0, 0]), image(t[k], [0, 0])] for k in range(6)]
dimers += [[image(h[k], [n, 0]), image(h[k+1], [n, 0])] for n in [1, 2] for k in [0, 2, 4]]
for corners in triangles:
    for n in range(3):
        ends = [(k, x + n, y) for k, (x, y) in corners if (x + n) % 3 != 0]
        dimers.append([image(t[k], [x % 3, 0]).at([x // 3, y]) for k, x, y in ends])
result = glc.local_product(large, blocks=dimers, order=5).run()
data["vbs36"] = result.energy.coefficients

# Small groups of dimers. Dimer n holds the spins 2n and 2n + 1.
groups = {  # number of dimers, links between them, order in λ
    "dimer": (1, [], 1),
    "link": (2, [(1, 2)], 5),                          # Fig. 4(c)
    "triangle": (3, [(0, 2), (2, 4), (4, 0)], 6),      # Fig. 4(b), a triangle without a dimer
    "hexagon": (3, [(1, 2), (3, 4), (5, 0)], 3),       # Fig. 2(d), three dimers on a hexagon
}
for name, (number, links, order) in groups.items():
    model = glc.model()
    spins = [model.add_spin(0.5) for i in range(2*number)]
    pairs = [spins[i:i+2] for i in range(0, 2*number, 2)]
    for i, j in pairs + [(spins[i], spins[j]) for i, j in links]:
        model.add_exchange(i, j, [0], 1)
    result = glc.local_product(model, blocks=pairs, order=order).run()
    data[name] = result.energy_per_cell.coefficients  # the whole group

with open("result.json", "w") as f:
    json.dump(data, f)
