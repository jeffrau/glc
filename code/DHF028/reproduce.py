"""Dusuel, Schmidt, Vidal and Zaffino, Phys. Rev. B 78, 125102 (2008). The Kitaev model on
the honeycomb lattice with every site replaced by a triangle,

    H = -Σ_α [J Σ_α-links σᵅ_i σᵅ_j + J' Σ_α'-links σᵅ_i σᵅ_j], Eqs. (1) and (2),
with J on the triangles and J' on the links (dimers) between them. It is expanded about
isolated dimers, J' = 1/2, and about isolated triangles, J = 1/(2√3).

For a fixed set of vortices the model reduces to one particle hopping on the lattice, with
amplitude ±2iJ or ±2iJ' on each link. The signs set the vortices, and the ground state fills
every negative level. The particle is represented here by one flipped spin in a magnet with
antisymmetric exchange. A field raises all levels by 4, so that no flip is the ground state.
"""
import json
from math import sqrt
import glc

def hopping(t):
    """Antisymmetric exchange that moves a flipped spin with amplitude ±it."""
    return [[0, -2*t, 0], [2*t, 0, 0], [0, 0, 0]]

def lattice(rows):
    """Cell with sites 1 to 6 of Fig. 1 in each row. Returns also the links between triangles."""
    cell = glc.unit_cell([1, 0], [0, rows])
    sites = [[cell.add_site([0, y]) for _ in range(6)] for y in range(rows)]
    links = []
    for y, (s1, s2, s3, s4, s5, s6) in enumerate(sites):
        below, row = divmod(y - 1, rows)
        # Eq. (5): 1 joins 4 of the cell at -n1, 2 joins 5 of the cell at -n2, 3 joins 6.
        links += [(s1, s4, [-1, 0]), (s2, sites[row][4], [0, below]), (s3, s6, [0, 0])]
    return cell, sites, links

data = {}

# 1. Isolated dimers, J = λ. Each row of cells has the signs of triangle 123, of triangle 456
# and of the link 1-4. The last sign changes the vortices in the dodecagons only.
patterns = {
    "free": [(1, 1, 1)],                       # no vortices
    "full": [(-1, -1, 1), (-1, -1, -1)],       # a vortex in every dodecagon
    "alternating": [(1, -1, 1)],
    "stripes": [(1, 1, 1), (-1, -1, 1)],
    "offset": [(1, -1, 1), (-1, 1, 1)],
}
for name, signs in patterns.items():
    cell, sites, links = lattice(len(signs))
    model = glc.model(cell, spin=0.5, field=[0, 0, 4])
    for s, (up, down, _) in zip(sites, signs):
        for triangle, sign in [(s[:3], up), (s[3:], down)]:
            for i in range(3):
                model.add_exchange(triangle[i], triangle[(i+1) % 3], [0, 0], hopping(2*sign))
    for i, (a, b, shift) in enumerate(links):
        # Three links per row, the first of them 1-4. 2J' = 1.
        model.add_exchange(a, b, shift, hopping(signs[i//3][2] if i % 3 == 0 else 1))
    calc = glc.local_product(model, blocks=[[a, b.at(shift)] for a, b, shift in links], order=8)
    calc.add_excitations()
    # The hopping of the lowest excitation is the Hamiltonian of the negative levels, plus 4.
    hops = calc.run(threads=8).hopping
    data[name] = [[c.real for c in hops[i, i, (0, 0, 0)]] for i in range(len(links))]

# 2. The correlation on one link is minus the derivative of the energy with respect to its
# coupling. compare.py takes it from four steps in that coupling, for one link per cell.
# Triangle 123 changes sign from row to row, so the vortices in the dodecagons alternate.
# W is the sum of W_p over the dodecagons that meet at the link.
cell, sites, links = lattice(2)
data["bonds"] = []
for link, row, W in [("1-4", 0, 0), ("2-5", 0, -2), ("2-5", 1, 2), ("3-1", 0, 1), ("3-1", 1, -1)]:
    energies = []
    for step in [-0.002, -0.001, 0.001, 0.002]:
        model = glc.model(cell, spin=0.5, field=[0, 0, 4])
        for y, (s, sign) in enumerate(zip(sites, [1, -1])):
            change = step if y == row else 0
            for i in range(3):
                J = 1 + change if link == "3-1" and i == 2 else 1  # times λ
                model.add_exchange(s[i], s[(i+1) % 3], [0, 0], hopping(2*sign*J))
                model.add_exchange(s[i+3], s[(i+1) % 3 + 3], [0, 0], hopping(2))
            for name, (a, b, shift) in zip(["1-4", "2-5", "3-6"], links[3*y:3*y+3]):
                J_prime = 1/2 + change if link == name else 1/2
                model.add_exchange(a, b, shift, hopping(2*J_prime))
        calc = glc.local_product(model, blocks=[[a, b.at(shift)] for a, b, shift in links], order=6)
        calc.add_excitations()
        hops = calc.run(threads=8).hopping
        # The energy per cell is half the sum of the negative levels. The field adds a constant.
        levels = [hops[i, i, (0, 0, 0)] for i in range(len(links))]
        energies.append([sum(c.real for c in terms)/2 for terms in zip(*levels)])
    data["bonds"].append([link, W, energies])

# 3. Isolated triangles without vortices, J' = λ. One triangle has levels -1, 0 and 1.
cell, (sites,), links = lattice(1)
triangles = [sites[:3], sites[3:]]
model = glc.model(cell, spin=0.5, field=[0, 0, 4])
for triangle in triangles:
    for i in range(3):
        model.add_exchange(triangle[i], triangle[(i+1) % 3], [0, 0], hopping(1/sqrt(3)))
for a, b, shift in links:
    model.add_exchange(a, b, shift, hopping(2))
for name, level in [("negative level", 1), ("zero level", 2)]:
    calc = glc.local_product(model, blocks=triangles, order=2)
    calc.add_excitations(levels=[[level], [level]])
    result = calc.run()
    hops = {"same": (0, 0, (0, 0, 0)),        # on one triangle
            "nearest": (0, 1, (0, 0, 0)),     # between the triangles of a cell
            "second": (0, 0, (1, 0, 0))}      # to the same triangle of the next cell
    data[name] = {key: [[c.real, c.imag] for c in result.hopping[r]] for key, r in hops.items()}
# The two bands of the zero level at a Dirac point of the honeycomb lattice.
point, = result.band_branches([[1/3, -1/3]])
data["Dirac point"] = [branch["energy"] for branch in point["branches"]]

with open("result.json", "w") as f:
    json.dump(data, f)
