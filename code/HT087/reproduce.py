"""Domb and Wood, Tables 1–2. K multiplies 4 Sᵢ · Sⱼ in the Boltzmann weight."""
import json, glc

data = {}
for name, vectors in {
    "diamond": [[0,1,1],[1,0,1],[1,1,0]],
    "sc": [[1,0,0],[0,1,0],[0,0,1]],
    "bcc": [[-1,1,1],[1,-1,1],[1,1,-1]],
    "fcc": [[0,1,1],[1,0,1],[1,1,0]],
}.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0,0,0])
    if name == "diamond":
        cell.add_site([.25,.25,.25])
    model = glc.model(cell, spin=.5)
    model.add_exchange(glc.neighbours(cell), -4)
    order = 9 if name == "fcc" else 11  # Two extra field insertions
    calc = glc.high_temperature(model, order=order, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=4)
    assert r["algorithm"] == "abstract_graphs"
    data[name] = [r.energy.coefficients_text, r.susceptibility("z").coefficients_text]

with open("result.json", "w") as f:
    json.dump(data, f)
