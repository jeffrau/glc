"""Spin-half Heisenberg series for two and three exchange shells."""
import glc
import json

cells = {"sc": [[1,0,0], [0,1,0], [0,0,1]],
         "bcc": [[-1,1,1], [1,-1,1], [1,1,-1]],
         "fcc": [[0,1,1], [1,0,1], [1,1,0]]}
data = {}
for lattice, vectors in cells.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0,0,0])
    data[lattice] = {}
    # Seven samples in J2/J1 give a spare check on the degree-five polynomial.
    for ratio in [-3, -2, -1, 0, 1, 2, 3, "three"]:
        if lattice == "fcc" and ratio == "three":
            continue
        model = glc.model(cell, spin=0.5)
        for shell, j in enumerate([1,1,1] if ratio == "three" else [1,ratio], 1):
            if j:
                model.add_exchange(glc.neighbours(cell, shell), -2*j)
        order = 8 if ratio in (1, "three") else 7
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("z", glc.spin([0,0,2]))
        result = calc.run(threads=1)
        assert result["algorithm"] == "abstract_graphs"
        data[lattice][ratio] = dict(e=result.log_partition().coefficients_text,
                                    j=result.susceptibility("z").coefficients_text[1:])
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
