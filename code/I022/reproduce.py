"""Singh, Phys. Rev. B 39, 9760 (1989), Eqs. (9a)-(9c).

Spin-1/2 antiferromagnet on the square lattice in a transverse field, Eq. (6),
    H = Σ_<ij> [J∥ Sᶻ_i Sᶻ_j + J⊥ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] + H Σ_i Sˣ_i,  J∥ = 1.
Energy, sublattice magnetization and transverse susceptibility at zero field, expanded
in x = J⊥/J∥ about the Néel state.

Turning every spin of one sublattice by π about x changes the sign of Sʸ and Sᶻ there.
The Néel state becomes a ferromagnet with one site per cell, and the field stays uniform.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[1, 0, 0], [0, -1, 0], [0, 0, -1]])

def expansion(order):
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True)

calc = expansion(10)
calc.add_observable("M", glc.spin("z"))
result = calc.run()

calc = expansion(7)
calc.add_static_response(glc.spin("x"))
chi = calc.run().static_response().susceptibility

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients,
               "moment": result.expectation("M").coefficients,
               "chi": chi.coefficients}, f)
