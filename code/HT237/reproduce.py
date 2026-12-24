"""XXZ free energy including the free-fermion limit, Eqs. (38), (46)–(48)."""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
bonds = glc.neighbours(cell)
data = []
for delta in (0, 0.5, -1, 1.5):
    for h in (0, 0.25, 0.75):
        # Eq. (38) uses Pauli matrices.
        model = glc.model(cell, spin=0.5, field=[0, 0, 2*h])
        model.add_exchange(bonds, [[2, 0, 0], [0, 2, 0], [0, 0, 2*delta]])
        result = glc.high_temperature(model, order=4).run(threads=1)
        data.append([delta, h, result.log_partition().coefficients])

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
