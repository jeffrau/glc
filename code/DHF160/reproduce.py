"""Sugimoto, Mori, Tohyama and Maekawa, Phys. Rev. B 87, 155143 (2013). Eqs. (1)-(4).

    H = Σ_j [Jp S_{j,u}·S_{j,l} + J1 (S_{j,u}·S_{j+1,u} + S_{j,l}·S_{j+1,l})
             + J2 (S_{j,u}·S_{j+2,u} + S_{j,l}·S_{j+2,l})]
is a two-leg spin-1/2 ladder. j counts the rungs, and u and l are the upper and lower leg.
Second-order series in α₁ = J1/Jp and α₂ = J2/Jp about isolated rungs, for the energy of one
triplet and for the bound pair of triplets at momentum q_x = π, with Jp = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
u, l = cell.add_site([0]), cell.add_site([0])

def expansion(alpha1, alpha2):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(u, l, [0], 1)
    for leg in (u, l):
        model.add_exchange(leg, leg, [1], alpha1)
        model.add_exchange(leg, leg, [2], alpha2)
    return glc.local_product(model, blocks=[[u, l]], order=2)

data = {}

# One triplet. Three directions give the terms in α₁², α₂² and α₁α₂.
data["hopping"] = {}
for name, alpha1, alpha2 in [("a1", 1, 0), ("a2", 0, 1), ("a1=a2", 1, 1)]:
    calc = expansion(alpha1, alpha2)
    calc.add_excitations()
    hopping = calc.run().hopping
    # Amplitudes to move by 0 to 4 rungs. The three triplet states are equivalent.
    data["hopping"][name] = [[c.real for c in hopping.get((0, 0, (r, 0, 0)), [0, 0, 0])]
                             for r in range(5)]

# The bound pair with total spin 1. A small α₂ of either sign gives the shift linear in α₂.
data["pair"] = []
for alpha2 in [0, -4e-6, 4e-6]:
    calc = expansion(1, alpha2)
    calc.add_two_particle()
    # Sᶻ of a rung in the bonding mode, Eq. (7).
    calc.add_dynamical_structure_factor({"rung": glc.spin("z", weights=[0.5, 0.5])})
    result = calc.run()
    for pole in result.pair_bound_series([[0.5]])[0].bound_states:
        if pole.multiplicity == 3:
            data["pair"].append({"alpha2": alpha2, "energy": pole.energy.coefficients,
                                 "weight": pole.weight("rung").coefficients,
                                 "ground state": result.energy_per_cell.coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
