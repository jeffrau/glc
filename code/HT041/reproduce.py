"""Unit nearest-neighbour Heisenberg exchange. Both series are per spin."""
import glc
import json

data = {}
for lattice, vectors in [("chain", [[1]]), ("square", [[1,0], [0,1]])]:
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for s in [0.5, 1, 1.5, 2]:
        model = glc.model(cell, spin=s)
        model.add_exchange(glc.neighbours(cell), 1)
        calc = glc.high_temperature(model, order=6, symmetry=True)
        calc.add_observable("z", glc.spin("z"))
        r = calc.run(threads=2)
        data[f"{lattice} S={s}"] = dict(logZ=r.log_partition().coefficients,
                                        chi=r.susceptibility("z").coefficients)
with open("result.json", "w") as f:
    json.dump(data, f)
