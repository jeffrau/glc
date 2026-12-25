"""Tomishige, Nasu and Koga, Phys. Rev. B 97, 094403 (2018). Bilayer Kitaev model.

Two honeycomb layers n = 1, 2 of spin 1/2, one directly above the other, Eq. (1),
    H = -JK Σ_n Σ_<ij>_α Sᵅ_{i,n} Sᵅ_{j,n} + JH Σ_i S_{i,1}·S_{i,2},  α = x, y, z.
Energies of one triplet, expanded in JK/JH about decoupled interlayer dimers. JH = 1.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# One interlayer dimer on each sublattice of the honeycomb, with a spin in each layer.
# Only the connections between cells matter, so every position is left at the origin.
a = [cell.add_site([0, 0]) for layer in (1, 2)]
b = [cell.add_site([0, 0]) for layer in (1, 2)]
model = glc.model(cell, spin=0.5)
for dimer in (a, b):
    model.add_exchange(*dimer, [0, 0], 1)
# The x, y and z bonds lead from a to b in these cells.
for axis, shift in enumerate([[0, 0], [1, 0], [0, 1]]):
    kitaev = [[0]*3 for _ in range(3)]
    kitaev[axis][axis] = -1
    for layer in range(2):
        model.add_exchange(a[layer], b[layer], shift, kitaev)

# Exchange inside a dimer is the unperturbed part. The paper stops at second order.
calc = glc.local_product(model, blocks=[a, b], order=2)
calc.add_excitations()
# Γ, M, K and a point of no symmetry, in units of the reciprocal lattice vectors.
bands = calc.run().band_branches([[0, 0], [1/2, 0], [1/3, -1/3], [0.17, 0.31]])

with open("result.json", "w") as f:
    json.dump(bands, f)
