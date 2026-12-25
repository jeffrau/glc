"""Devakul and Singh, Phys. Rev. B 90, 054415 (2014), Figs. 2 and 3.

Transverse-field Ising model on the simple cubic lattice, in Pauli matrices,
    H = -h Σ_i σˣ_i - J Σ_<ij> σᶻ_i σᶻ_j.
Eq. (1) writes S for σ. Its critical point, h/J = 5.15, is the one for Pauli matrices.
Ground-state Rényi entropy S_α per unit area of a flat interface between two halves of the
lattice, expanded in J/h about J = 0 and in h/J about h = 0. The paper reaches orders 14 and 22.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
# h = J = 1 and σ = 2S.
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

expansions = {
    "high field": glc.high_field(model, order=8),
    "low field": glc.ising(model, axes=[[0, 0, 1]], order=14),  # about the state with all spins up
}
data = {}
for name, calc in expansions.items():
    # The plane z = 1/2 lies between two layers of the lattice.
    result = ex.renyi_entropy(calc, planes=[([0, 0, 1], 0.5)], indices=[2, 6, 10], threads=8)
    data[name] = {alpha: result.series(alpha).coefficients for alpha in (2, 6, 10)}

with open("result.json", "w") as f:
    json.dump(data, f)
