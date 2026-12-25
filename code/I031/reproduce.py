"""Singh, Phys. Rev. B 47, 12337 (1993), Table I.

Spin-1/2 antiferromagnet on the square lattice, Eq. (1), with Jz = 1,
    H = Σ_<ij> [Jz Sᶻ_i Sᶻ_j + Jxy (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)].
Transverse correlations of two spins in the ground state, expanded in x = Jxy/Jz about the
Néel state.

Turning every spin of one sublattice by π about y changes the sign of Sˣ and Sᶻ there.
The Néel state becomes a ferromagnet with one site per cell, and <Sʸ_0 Sʸ_r> stays the same.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

calc = glc.ising(model, axes=[[0, 0, 1]], order=9, algorithm="sites", symmetry=True)
calc.add_static_structure_factor({"Sy": glc.spin("y")})
result = calc.run(threads=8)

# Displacements r = (x, y, 0) with the coefficients of <Sʸ_0 Sʸ_r>. <Sʸ> is zero.
pairs = [[r, [c.real for c in series]]
         for r, series in result.connected_correlations("Sy", "Sy").items()]

with open("result.json", "w") as f:
    json.dump(pairs, f)
