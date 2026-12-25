"""Singh, Fisher and Shankar, Phys. Rev. B 39, 2562 (1989), Eqs. (2.1) and (2.2).

Spin-1/2 antiferromagnetic XXZ chain, Eq. (1.1),
    H = Σ_i [Δ Sᶻ_i Sᶻ_{i+1} + Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}].
In units of Δ the transverse terms carry the factor y = 1/Δ, and the expansion is in y about
the Néel state. Longitudinal and transverse structure factors at momentum π, to orders y²²
and y¹².

Rotating every other spin by π about y turns the Néel state into a ferromagnet with one
site per cell: Sˣ and Sᶻ change sign there and Sʸ does not. So Sʸ keeps its momentum π,
and Sᶻ at momentum π becomes Sᶻ at momentum 0.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

data = {}
for axis, momentum, order in [("z", 0, 22), ("y", 1/2, 12)]:  # momentum in units of 2π
    calc = glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True)
    calc.add_static_structure_factor({"S": glc.spin(axis)})
    # Connected correlations summed over all distances, for spins of length 1/2.
    data[axis + axis] = calc.run(threads=8).variance("S", momentum=[momentum]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
