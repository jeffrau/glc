"""Rojas, de Souza, Corrêa Silva and Thomaz, Eur. Phys. J. B 46, 385 (2005), Appendix B.

    H = Σ_i [J (sˣ_i sˣ_{i+1} + sʸ_i sʸ_{i+1} + Δ sᶻ_i sᶻ_{i+1}) - h sᶻ_i + D (sᶻ_i)²],  Eq. (2),
for the spin-S chain with J = 1 and h = D = 0. The paper rescales the spin operators to unit
length, s = S/√(S(S + 1)). Series in β for log Z per spin, through β⁷.
"""
import json
from itertools import product
import glc

spins = [0.5, 1, 1.5, 2, 2.5]
anisotropies = [0, 0.5, -1, 1.5]

cell = glc.unit_cell([1])
cell.add_site([0])
data = {}
for i, (S, Delta) in enumerate(product(spins, anisotropies)):
    J = 1/(S*(S + 1))  # the exchange between spins of length √(S(S + 1))
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), [[J, 0, 0], [0, J, 0], [0, 0, J*Delta]])
    result = glc.high_temperature(model, order=7).run()
    data[f"xxz_chain_{i}"] = result.log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
