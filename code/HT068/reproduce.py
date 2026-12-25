"""Jou and Chen, J. Phys. C 6, 2713 (1973). Spin-1/2 anisotropic Heisenberg ferromagnet on a chain.

    H = -2J Σ_<ij> [Sᶻ_i Sᶻ_j + η (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  Eq. (1).
High-temperature series for the susceptibility along z, per site, in β = 1/kT through β⁸,
with J = gμ = 1.
"""
import json
from fractions import Fraction
import glc

cell = glc.unit_cell([1])
cell.add_site([0])

data = {}
for i in range(7):
    eta = Fraction(i, 6)  # 0 is the Ising model and 1 the Heisenberg model
    Jxy = str(-2*eta)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[Jxy, 0, 0], [0, Jxy, 0], [0, 0, -2]])
    # χ through βⁿ takes order n + 1, since χ enters ln Z as βχh²/2.
    # The paper's coefficients are exact, so use exact fractions.
    calc = glc.high_temperature(model, order=9, arithmetic="rational")
    calc.add_observable("Sz", glc.spin("z"))
    data[i] = calc.run().susceptibility("Sz").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
