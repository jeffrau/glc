"""Tennant et al., Phys. Rev. B 67, 054414 (2003). Magnons in copper nitrate, Cu(NO3)2·2.5D2O.

Alternating spin-1/2 chain of dimers m with spins - and +, Eq. (1),
    H = J Σ_m [S_{m,-}·S_{m,+} + α S_{m,+}·S_{m+1,-}].
Expansion in α about isolated dimers, with J = 1: neutron intensity of one magnon, and energy
and intensity of the S = 1 bound state of two magnons.
"""
import json
import glc

# One dimer per cell of length d. The intensity depends on kd and on Q·ρ, where ρ joins the
# two spins of a dimer. With ρ = d/3 along the chain Q·ρ = kd/3, and three zones in kd
# separate the terms in cos(Q·ρ) and sin(Q·ρ).
cell = glc.unit_cell([1])
minus, plus = cell.add_site([0]), cell.add_site([1/3])
model = glc.model(cell, spin=0.5)
model.add_exchange(minus, plus, [0], 1)
model.add_exchange(plus, minus, [1], 1)  # multiplied by α

# Eq. (4) goes to α³, the results for the bound state to α².
calc = glc.local_product(model, blocks=[[minus, plus]], order=3)
momenta = [[j/16] for j in range(48)]  # kd/2π
calc.add_two_particle(momenta=momenta)
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
result = calc.run()

# Intensity of one magnon in S^zz(Q), per spin.
one_magnon = [result.one_particle_weight("Sz", momentum=k).coefficients for k in momenta]
# Hopping amplitude of one magnon by n dimers.
hopping = [[c.real for c in result.hopping[0, 0, (n, 0, 0)]] for n in range(4)]

# The S = 1 bound state exists within π/3 of kd = π, 3π, ... The last momentum is 3π.
bound = {}
for point in result.pair_bound_series([[0.45], [0.475], [0.5], [0.525], [0.55], [1.5]]):
    for pole in point.bound_states:
        if pole.multiplicity == 3:
            bound[point["q"][0]] = {"energy": pole.energy.coefficients,
                                    "intensity": pole.weight("Sz").coefficients}

with open("result.json", "w") as f:
    json.dump({"momenta": momenta, "one magnon": one_magnon, "hopping": hopping, "bound": bound}, f)
