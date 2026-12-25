"""Durczewski, J. Phys. C 6, L413 (1973). Uniaxial ferromagnet on the simple cubic lattice in a
field perpendicular to its easy axis z.

    H = -2J { Σ_<ij> [S_i·S_j + k Sᶻ_i Sᶻ_j] + h Σ_i Sˣ_i },  spin s, Eq. (1).
High-temperature series per site in β = J/k_B T at fixed h: the specific heat through β⁴ and the
susceptibilities χˣˣ along the field and χᶻᶻ along the easy axis, also through β⁴.
"""
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])

data = {}
for s in [0.5, 1, 1.5]:
    for k in [0, 0.5, 1]:
        for h in [0, 0.5, 1]:
            model = glc.model(cell, spin=s, field=[2*h, 0, 0])
            model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, -2*(1 + k)]])
            # χ through β⁴ takes order 5, since χ enters ln Z as β times half the field squared.
            calc = glc.high_temperature(model, order=5, symmetry=True)
            calc.add_observable("Sx", glc.spin("x"))
            calc.add_observable("Sz", glc.spin("z"))
            result = calc.run()
            data[f"{s},{k},{h}"] = {"C": result.heat_capacity().coefficients,
                                    "x": result.susceptibility("Sx").coefficients,
                                    "z": result.susceptibility("Sz").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
