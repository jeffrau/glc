"""Spin-half exchange polynomial in Appendix I."""
import glc
import json

cells = {"sc": [[1,0,0], [0,1,0], [0,0,1]],
         "bcc": [[-1,1,1], [1,-1,1], [1,1,-1]],
         "fcc": [[0,1,1], [1,0,1], [1,1,0]]}
data = {}
for lattice, vectors in cells.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0,0,0])
    data[lattice+" uniform"] = {}
    for k in range(-3,5):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), -2)
        if k:
            model.add_exchange(glc.neighbours(cell,2), -2*k)
        calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("z", glc.spin([0,0,2]))
        result = calc.run(threads=1)
        assert result["algorithm"] == "abstract_graphs"
        data[lattice+" uniform"][k] = result.susceptibility("z").coefficients_text[1:]

# The two BCC ordering wavevectors use primitive reciprocal coordinates.
# Two noncommuting source insertions require the spatial Kubo susceptibility.
cell = glc.unit_cell(*cells["bcc"])
cell.add_site([0,0,0])
for k in range(-3, 5):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -6)
    if k:
        model.add_exchange(glc.neighbours(cell,2), -2*k)
    calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs")
    calc.add_expectation({"z": glc.spin("z")})
    calc.add_susceptibility("z", spatial=True)
    result = calc.run(threads=1)
    assert result["algorithm"] == "abstract_graphs"
    for mode, q in [("I", [.5,.5,.5]), ("II", [.25,.25,.25])]:
        chi = result.susceptibility("z", momentum=q)
        data.setdefault("bcc "+mode, {})[k] = chi.coefficients[1:]
with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
