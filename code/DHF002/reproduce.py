"""Jahromi et al., Commun. Phys. 7, 319 (2024), arXiv:2111.06132, Appendices E and F.

Antiferromagnetic Kitaev model on the honeycomb lattice in a [111] field, for spin S, Eq. (1),
    H = J Σ_α Σ_<ij>_α Sᵅ_i Sᵅ_j + h Σ_i (Sˣ_i + Sʸ_i + Sᶻ_i),  α = x, y, z.
Expansion in J/h about the fully polarized state: ground-state energy, energy of the lower
magnon at k = 0 (the gap), and the weight of that magnon in Sᶻ_A - Sᶻ_B.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([sqrt(3)/2, 3/2], [-sqrt(3)/2, 3/2], coordinates="fractional")
A, B = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

# For each 2S, the highest order of the energy, and of the gap and weight.
# The paper has the same orders for the energy and weight, and one or two more for the gap.
orders = {1: (9, 8), 2: (8, 6), 3: (7, 6), 4: (7, 6)}

data = {}
for twice_S, (energy_order, magnon_order) in orders.items():
    # The field term in GLC is -B·S. Reversing every spin gives the paper's sign and does not
    # change the exchange. With h = J = 1 the results are series in J/h, with energies over h.
    model = glc.model(cell, spin=twice_S/2, field=[1, 1, 1])
    # The x, y and z links lead from A to B in these cells.
    model.add_exchange(A, B, [0, 0], [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    model.add_exchange(A, B, [-1, 0], [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    model.add_exchange(A, B, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])

    # Threads share GLC's memory limit. With more than two, spin 2 does not fit.
    energy = glc.high_field(model, order=energy_order, symmetry=True).run(threads=2).energy

    calc = glc.high_field(model, order=magnon_order, symmetry=True)
    calc.add_excitations(momenta=[[0, 0]])
    calc.add_dynamical_structure_factor({"Sz_A - Sz_B": glc.spin("z", weights=[1, -1])})
    result = calc.run(threads=2)
    # The two magnons at k = 0 are even and odd under exchange of A and B, and split at first
    # order. Only the odd one, which is the lower, has any weight in Sᶻ_A - Sᶻ_B.
    gap = min((b.energy.coefficients for b in result.branches([0, 0])), key=lambda e: e[1])
    weight = result.one_particle_weight("Sz_A - Sz_B", momentum=[0, 0])  # per site

    data[f"kitaev_111_2S_{twice_S}"] = {"energy": energy.coefficients, "gamma_gap": gap,
                                        "weight": weight.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
