"""Breuckmann, Placke and Roy, Phys. Rev. E 101, 022124 (2020), Tables I and IV.

Ferromagnetic Ising model on hyperbolic lattices:
    H = -J Σ_<ij> σ_i σ_j,  σ_i = ±1,  J > 0.
In {p,q} the faces have p sides and q bonds meet at each site. In {5,3,k} pentagons form
dodecahedra, with k of them around each bond. The paper expands the susceptibility
    χ = (1/N) Σ_ij <σ_i σ_j>  in powers of  v = tanh(J/T).

GLC cannot take a hyperbolic lattice. It gives <σ_i σ_j> for all pairs of sites in single faces and
in small groups of faces that share bonds, in powers of J/T. compare.py builds χ of the lattices
from them.
"""
import json
from itertools import combinations
import glc

# Number of sites on the outline, bonds inside it, and the highest power of J/T needed.
clusters = {
    "ring 3": (3, [], 7), "ring 5": (5, [], 14), "ring 6": (6, [], 14),
    "ring 7": (7, [], 16), "ring 8": (8, [], 19), "ring 9": (9, [], 10),
    "ring 10": (10, [], 10), "ring 14": (14, [], 14),
    "two triangles": (4, [(0, 2)], 7), "two pentagons": (8, [(0, 4)], 14),
    "two hexagons": (10, [(0, 5)], 14), "two heptagons": (12, [(0, 6)], 16),
    "two octagons": (14, [(0, 7)], 19),
    # Three faces in a row. The outer two pentagons meet at a site or do not touch.
    "three triangles": (5, [(0, 2), (2, 4)], 7),
    "three pentagons, touching": (11, [(0, 4), (4, 8)], 14),
    "three pentagons, apart": (11, [(0, 4), (5, 9)], 14),
    # Four triangles: one in the middle, all around one site, or in a straight strip.
    "star": (6, [(0, 2), (2, 4), (4, 0)], 7),
    "fan": (6, [(0, 2), (0, 3), (0, 4)], 7),
    "strip": (6, [(0, 2), (2, 5), (3, 5)], 7),
    # Three heptagons around site 15.
    "three heptagons": (15, [(0, 15), (5, 15), (10, 15)], 16)}

data = {}
for name, (outline, inside, order) in clusters.items():
    N = 16 if name == "three heptagons" else outline
    # The cluster is one cell of a chain with no bonds between cells.
    cell = glc.unit_cell([N])
    sites = [cell.add_site([i]) for i in range(N)]
    model = glc.model(cell, spin=glc.classical_ising())
    for i, j in [(i, (i+1) % outline) for i in range(outline)] + inside:
        model.add_exchange(sites[i], sites[j], [0], -1)

    # The three heptagons need more than the default 100,000 clusters.
    calc = glc.high_temperature(model, order=order, limits={"max_clusters": 2_000_000})
    calc.add_static_structure_factor(
        {str(i): glc.spin("z", weights=[int(i == j) for j in range(N)]) for i in range(N)})
    result = calc.run(threads=8)
    data[name] = [[i, j, [c.real for c in result.connected_correlation(str(i), str(j), [0])]]
                  for i, j in combinations(range(N), 2)]

with open("result.json", "w") as f:
    json.dump(data, f)
