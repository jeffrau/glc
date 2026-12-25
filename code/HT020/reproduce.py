"""Misguich, Bernu and Pierre, Phys. Rev. B 68, 113409 (2003). Square-lattice J1-J2 model.

    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ij>> S_i·S_j,  spin 1/2,
with first and second neighbours. Heat capacity per spin to order β².
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# J1 alone and J2 alone give the two squared terms. Both together give the J1 J2 term.
data = []
for J1, J2 in [(1, 0), (0, 1), (1, 1)]:
    model = glc.model(cell, spin=0.5)
    if J1:
        model.add_exchange(glc.neighbours(cell), J1)
    if J2:
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
    result = glc.high_temperature(model, order=2).run()
    data.append({"J1": J1, "J2": J2, "C": result.heat_capacity().coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
