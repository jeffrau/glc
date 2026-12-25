"""Koga, Tomishige and Nasu, J. Supercond. Nov. Magn. 32, 1827 (2019), Table 1.

Bilayer Kitaev model, spin 1/2 on two stacked honeycomb layers, Eq. (1),
    H = -JK Σ_<ij>α,n Sᵅ_i,n Sᵅ_j,n + JH Σ_i S_i,1·S_i,2,
where n = 1, 2 is the layer and α = x, y, z depends on the direction of the bond. Series in
JK/JH about the singlets of JH for the ground-state energy, through order 14 of the 30 in the
paper. The correlation S_1·S_2 of a dimer is measured directly through order 6.
"""
import json
import glc

# Two dimers per cell, one on each sublattice of the honeycomb lattice.
cell = glc.unit_cell([1, 0], [0, 1])
a1, a2, b1, b2 = [cell.add_site([0, 0]) for _ in range(4)]  # sublattice and layer
model = glc.model(cell, spin=0.5)
dimers = [model.add_exchange(a1, a2, [0, 0], 1), model.add_exchange(b1, b2, [0, 0], 1)]
# The x bond lies in the cell. The y and z bonds lead to the next cells.
# GLC expands in the exchange between dimers, so JK is set to one.
for a, b in [(a1, b1), (a2, b2)]:
    model.add_exchange(a, b, [0, 0], [[-1, 0, 0], [0, 0, 0], [0, 0, 0]])
    model.add_exchange(a, b, [1, 0], [[0, 0, 0], [0, -1, 0], [0, 0, 0]])
    model.add_exchange(a, b, [0, 1], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
blocks = [[a1, a2], [b1, b2]]

# Order 14 needs more than the default limit of 100,000 clusters of dimers.
calc = glc.local_product(model, blocks=blocks, order=14, limits={"max_clusters": 3_000_000})
energy = calc.run(threads=8).energy_per_cell.coefficients

# The correlation needs many more clusters than the energy, which limits its order.
calc = glc.local_product(model, blocks=blocks, order=6)
calc.add_observable("S1.S2", glc.bond_energy(dimers))  # JH = 1
correlation = calc.run(threads=8).expectation("S1.S2", per="cell").coefficients

# Both are sums over the two dimers of a cell.
with open("result.json", "w") as f:
    json.dump({"energy": energy, "correlation": correlation}, f)
