"""Wouters et al., Phys. Rev. Lett. 113, 117202 (2014), Supplemental Figs. 4 and 5.

A quench from the Néel state to the XXZ chain, Eq. (2) with J = 1,
    H = Σ_j [Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1} + Δ Sᶻ_j Sᶻ_{j+1}] + constant.
Numerical linked cluster expansion for <σᶻ_1 σᶻ_3> in the diagonal ensemble, the average over
infinite time. The clusters are open chains of up to 13 spins. The paper has up to 18.

Turning every second spin by 180 degrees about x makes the initial state uniform, with all spins
up. It changes the sign of the y and z terms of H, and leaves σᶻ_j σᶻ_{j+2} as it is. The paper
starts from the sum of the two Néel states. For a part of the infinite chain this is a mixture of
the two, and both have the same <σᶻ_1 σᶻ_3>, so one of them is enough.
"""
import json
import glc

data = {}
for Delta in (1, 1.01, 1.1, 1.2, 1.5, 2, 2.5, 3):
    model = glc.model()
    spin = model.add_spin(0.5)
    model.add_exchange(spin, spin, [1], [[1, 0, 0], [0, -1, 0], [0, 0, -Delta]])
    second = model.add_exchange(spin, spin, [2], 0)  # no coupling, only to measure this pair

    # In one dimension the rectangles are intervals of 1, 2, 3, ... spins.
    calc = glc.diagonal_ensemble_nlce(model, initial=glc.spin_product([0, 0, 1]), order=13,
                                      expansion=glc.rectangles(), arithmetic="double")
    calc.add_expectation("zz", glc.bond_operator(second.bond, [[0, 0, 0], [0, 0, 0], [0, 0, 4]]))
    # Only one cluster is large. A single thread leaves it all of the memory.
    result = calc.run(threads=1)
    # Values per spin, summed through 1, 2, ..., 13 spins.
    data[Delta] = [value for value, in result.expectation("zz").values]

with open("result.json", "w") as f:
    json.dump(data, f)
