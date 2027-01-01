"""Schellenberger, Hörmann and Schmidt, Phys. Rev. B 106, 104403 (2022), Figs. 4 and 7(a).

Antiferromagnetic Kitaev model on the honeycomb lattice in a [111] field, Eq. (1),
    H = -h Σ_i (σˣ_i + σʸ_i + σᶻ_i) + J Σ_α Σ_<ij>_α σᵅ_i σᵅ_j,  α = x, y, z,
expanded in J about the polarized state, with h = 1. The operator is σᶻ on one site. Its
total weight is 1 and splits into parts Iₙ with n spin flips in the final state, Eq. (8).

Eq. (2) takes 2h for the energy of a spin flip, but the field in Eq. (1) gives 2√3 h. Eq. (1)
is used here. The prefactor 1/(6√3) of the exchange in Eq. (2) also needs 2√3 h.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([sqrt(3)/2, 3/2], [-sqrt(3)/2, 3/2], coordinates="fractional")
A, B = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

# σ = 2S, so the field on S is 2h and the exchange 4J. With h = J = 1 the results are
# series in J.
model = glc.model(cell, spin=0.5, field=[2, 2, 2])
# The x, y and z links lead from A to B in these cells.
model.add_exchange(A, B, [0, 0], [[4, 0, 0], [0, 0, 0], [0, 0, 0]])
model.add_exchange(A, B, [-1, 0], [[0, 0, 0], [0, 4, 0], [0, 0, 0]])
model.add_exchange(A, B, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 4]])

# A single site is an average over all momenta. At order 7 the weights contain harmonics up
# to 7 cells, which a grid of 8 × 8 momenta averages exactly.
momenta = [[i/8, j/8] for i in range(8) for j in range(8)]

sigma = glc.spin([0, 0, 2], site=A)
calc = glc.high_field(model, order=7)
calc.add_observable("sigma", sigma)
calc.add_two_particle(momenta=momenta)  # one and two spin flips
calc.add_dynamical_structure_factor({"sigma": sigma})
result = calc.run(threads=8)

data = {
    "mean": result.expectation("sigma", per="cell").coefficients,
    "one": [result.one_particle_weight("sigma", momentum=q).coefficients for q in momenta],
    # GLC gives the weight of two flips to one order more than the rest.
    "two": [point.total_weight("sigma").truncate(7).coefficients
            for point in result.pair_weight_series(momenta)],
}
# Fig. 7(a), Γ. Assume a common seventh-order truncation for hopping and interaction.
# The three highest finite-box energies are ranks, even when no isolated pole exists.
# The fourth column is the upper edge for two free particles. A spin flip costs 2√3 h.
data["gamma"] = []
for i in range(50):
    point, = result.pair_spectrum([[0, 0]], at=i/49, order=7, solver="box", cutoff=7, mesh=48)
    energies = [*point["box_energies"][:-4:-1], point["continuum"][-1][1]]
    data["gamma"].append([energy/(2*sqrt(3)) for energy in energies])

with open("result.json", "w") as f:
    json.dump(data, f)
