"""Domb and Wood, Phys. Lett. 8, 20 (1964), Eqs. (5)-(8). Spin-1/2 Heisenberg ferromagnet.

    H = -(J/s²) Σ_<ij> s_i·s_j - (mH/s) Σ_i s_zi,  s = 1/2,  J = 1,
on the linear chain. The paper writes the sum over i, j. Here each pair of neighbours counts once,
which its e_8 and e_9 confirm. High-temperature series for ln Z per spin at zero field, through
order nine in βJ, and for the zero-field susceptibility, through order eight beyond the Curie law.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -4)  # 1/s² = 4

# The order counts two powers of β that belong to the field.
calc = glc.high_temperature(model, order=10, arithmetic="rational")
calc.add_observable("m", glc.spin([0, 0, 2]))  # s_z/s, the moment in units of m
result = calc.run()

data = {"log Z": result.log_partition().coefficients_text,
        "chi": result.susceptibility("m").coefficients_text}
with open("result.json", "w") as f:
    json.dump(data, f)
