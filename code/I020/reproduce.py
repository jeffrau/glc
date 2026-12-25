"""Affleck, Gelfand and Singh, J. Phys. A 27, 7313 (1994). Plane of coupled spin-1/2 chains.

Square lattice with exchange Jx = 1 along the chains and Jy between them, Eq. (3.1):
    H = Σ_{<ij> along x} [Sᶻ_i Sᶻ_j + α (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] + Jy Σ_{<ij> along y} [same].
Expansion in α about the Néel state. Ground-state energy per spin and sublattice magnetization to
order α¹⁰.
"""
import json
import glc

# Two sublattices, A up and B down.
cell = glc.unit_cell([1, 1], [1, -1])
A = cell.add_site([0, 0])
B = cell.add_site([1, 0])

data = {}
for Jy in (0.01, 0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 0.9, 1.0):
    model = glc.model(cell, spin=0.5)
    # The neighbours of A at +x, -x, +y and -y.
    model.add_exchange(A, B, [0, 0], 1)
    model.add_exchange(A, B, [-1, -1], 1)
    model.add_exchange(A, B, [0, -1], Jy)
    model.add_exchange(A, B, [-1, 0], Jy)
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=10, symmetry=True, algorithm="sites")
    calc.add_observable("M", glc.spin("z", weights=[1, -1]))
    result = calc.run(threads=8)
    data[Jy] = {"E": result.energy.coefficients, "M": result.expectation("M").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
