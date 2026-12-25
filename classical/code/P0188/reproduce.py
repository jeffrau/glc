"""Rojas, de Souza and Moura-Melo, Physica A 373, 324 (2007). Spin-S Ising chain.

    H = J' Σ_j Sᶻ_j Sᶻ_(j+1),  Sᶻ = -S, ..., S,  Eq. (8)
High-temperature series for ln Z per site in J'/kT, for S = 1/2, 1 and 3/2.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])

data = {}
# The paper prints its series through order 14 for every S.
for name, S, order in [("chain1", 1/2, 14), ("chain2", 1, 10), ("chain3", 3/2, 10)]:
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                arithmetic="rational")
    ln_Z = calc.run().log_partition().coefficients
    data[name] = [str(c) for c in ln_Z]

with open("result.json", "w") as f:
    json.dump(data, f)
