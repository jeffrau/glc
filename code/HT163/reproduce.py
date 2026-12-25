"""Rojas, Corrêa Silva, Moura-Melo, de Souza and Thomaz, arXiv:cond-mat/0210068. Spin-1 XXZ chain.

    H = Σ_i [J (S⁺_i S⁻_{i+1} + S⁻_i S⁺_{i+1}) + Δ Sᶻ_i Sᶻ_{i+1} - h Sᶻ_i + D (Sᶻ_i)²],  Eq. (1),
with S± = (Sˣ ± iSʸ)/√2, so the J term is J (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}).
High-temperature series for log Z per site through β⁶, which gives the free energy
W = -log(Z)/(βN) through β⁵.
"""
import json
from itertools import product
import glc

cell = glc.unit_cell([1])
site = cell.add_site([0])
_, _, Sz = glc.spin_components()

# The coefficient of βⁿ in log Z has degree n in J, h, Δ and D together, so D = 1 loses nothing.
# Only J² and h² occur. Four values of J, four of h and seven of Δ fix a polynomial of degree six.
D = 1
data = []
for J, h, Delta in product([0, 0.5, 1, 1.5], [0, 0.5, 1, 1.5], [-1.5, -1, -0.5, 0, 0.5, 1, 1.5]):
    model = glc.model(cell, spin=1, field=[0, 0, h])
    model.set_onsite(site, D*Sz**2)
    model.add_exchange(glc.neighbours(cell), [[J, 0, 0], [0, J, 0], [0, 0, Delta]])
    result = glc.high_temperature(model, order=6).run()
    data.append({"J": J, "h": h, "Delta": Delta, "log_partition": result.log_partition().coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
