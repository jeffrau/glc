"""Domb and Sykes, Phys. Rev. 128, 168 (1962). Ising ferromagnet of spin s on the fcc lattice.

    H = -(J/s²) Σ_<ij> s_zi s_zj,  s = 1/2 and 1.
High-temperature series for ln Z per spin at zero field, through order eight in J/(s² kT).
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

data = {}
for s in [0.5, 1]:
    model = glc.model(cell, spin=s)
    # In units of J/s², so that the powers of 1/T are those of J/(s² kT).
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs")
    data[f"ising,{s}"] = calc.run().log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
