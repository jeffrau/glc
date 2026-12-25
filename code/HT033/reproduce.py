"""Bühler, Elstner and Uhrig, Eur. Phys. J. B 16, 475 (2000). Uniform spin-1/2 chain.

Eq. (1) without the second-neighbour exchange (α = 0) is
    H = Σ_i (J S_i·S_{i+1} - h Sᶻ_i),  with h in units of gμ_B.
High-temperature series at h = 0, per spin and for J = 1: the heat capacity through β²⁴ and
the susceptibility through β²⁵.
"""
import json
import glc

J = 1

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1], J)

# χ enters log Z as βχh²/2, so χ through β²⁵ takes order 26.
calc = glc.high_temperature(model, order=26, symmetry=True)
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"C": result.heat_capacity().coefficients,
               "chi": result.susceptibility("Sz").coefficients}, f)
