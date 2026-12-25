"""Rietman, Nienhuis and Oitmaa, J. Phys. A 25, 6577 (1992), Table 1.

Ising ferromagnet on hyperlattices, the regular tilings of the hyperbolic plane,
    -βH = K Σ_<ij> S_i S_j,  S_i = ±1.
The (v, f) lattice has v neighbours per site and faces with f sides. The table is for (7, 3),
triangles, and (5, 5), pentagons.

The translations of a hyperlattice do not commute, so GLC cannot take it as a lattice. compare.py
builds the bulk series from small patches of faces. Here GLC gives ln Z and all <S_i S_j> on each
patch in powers of K, as exact fractions.
"""
import json
from itertools import combinations
import glc

# A patch starts with one face. Each pair (n, side) glues a new face to that side of face n.
patches = {
    "tri7": {
        "face": [],
        "two faces": [(0, 0)],
        "three faces": [(0, 0), (0, 1)],
        "four, star": [(0, 0), (0, 1), (0, 2)],
        "four, zigzag": [(0, 0), (0, 1), (1, 1)],
        "four, fan": [(0, 0), (0, 1), (1, 2)],         # all share one corner
    },
    "penta5": {
        "face": [],
        "two faces": [(0, 0)],
        "three faces, fan": [(0, 0), (0, 1)],          # all share one corner
        "three faces, open": [(0, 0), (0, 2)],
    },
}
data = {}
# The paper goes to x¹⁴ on both lattices, x = tanh K. The (7, 3) series are compared through x⁷.
for lattice, f, order in [("tri7", 3, 7), ("penta5", 5, 14)]:
    # A single bond, a ring as long as the last order, and the patches.
    clusters = {"bond": [(0, 1)], "ring": [(i, i+1) for i in range(order-1)] + [(0, order-1)]}
    for name, joints in patches[lattice].items():
        faces = [list(range(f))]
        for n, side in joints:
            a, b = faces[n][side], faces[n][(side+1) % f]
            new = 1 + max(max(face) for face in faces)
            faces.append([b, a] + list(range(new, new+f-2)))
        clusters[name] = sorted({tuple(sorted(bond)) for face in faces
                                 for bond in zip(face, face[1:] + face[:1])})

    data[lattice] = {}
    for name, bonds in clusters.items():
        # The cluster is one cell of a chain with no bonds between cells.
        N = 1 + max(max(bond) for bond in bonds)
        cell = glc.unit_cell([N])
        sites = [cell.add_site([i]) for i in range(N)]
        model = glc.model(cell, spin=0.5)
        for i, j in bonds:
            # S_i = 2Sᶻ_i for a spin 1/2, so -K S_i S_j is -4K Sᶻ_i Sᶻ_j.
            model.add_exchange(sites[i], sites[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
        # Order 14 needs more than the default number of graphs.
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                    arithmetic="rational", limits={"max_clusters": 20_000_000})
        calc.add_static_structure_factor({"S": glc.spin([0, 0, 2])})
        result = calc.run()
        data[lattice][name] = {
            "sites": N, "bonds": len(bonds),
            "log Z": [str(c) for c in result.log_partition(per="cell").coefficients],  # without N ln 2
            "correlations": [[i, j, [str(c) for c in result.connected_correlation(("S", i), ("S", j))]]
                             for i, j in combinations(range(N), 2)]}

with open("result.json", "w") as file:
    json.dump(data, file)
