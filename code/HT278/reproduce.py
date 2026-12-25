"""Destri and de Vega, Nucl. Phys. B 438, 413 (1995). Free energy of the XXZ chain in a field.

Eqs. (4.1) and (4.4), with the energy in the field included and the constant J cos γ left out:
    H = -J Σ_n [σˣ_n σˣ_{n+1} + σʸ_n σʸ_{n+1} - cos γ σᶻ_n σᶻ_{n+1}] - h Σ_n σᶻ_n.
High-temperature series of log Z per site and of its second and fourth derivatives in h, all at
h = 0 and through β⁴.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])

data = []
for J in (1, 2):
    # Exact arithmetic does not take decimal couplings. With z4 = 4 cos γ they are all integers.
    for z4 in (0, 2, -2, 3, -3):
        model = glc.model(cell, spin=0.5)
        # σ = 2S, which gives 4 for each product of two.
        model.add_exchange(glc.neighbours(cell), [[-4*J, 0, 0], [0, -4*J, 0], [0, 0, J*z4]])
        calc = glc.high_temperature(model, order=4, field_order=4, arithmetic="rational")
        calc.add_observable("σz", glc.spin([0, 0, 2]))
        result = calc.run()
        data.append({"J": J, "z": z4/4,
                     "log Z": [float(x) for x in result.log_partition().coefficients],
                     "d2": [float(x) for x in result.field_derivative("σz", 2).coefficients],
                     "d4": [float(x) for x in result.field_derivative("σz", 4).coefficients]})

with open("result.json", "w") as f:
    json.dump(data, f)
