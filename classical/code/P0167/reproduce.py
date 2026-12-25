"""Fisher, Proc. R. Soc. A 254, 66 (1960), Eq. (37). A super-exchange antiferromagnet.

A square lattice of non-magnetic Ising spins has a magnetic Ising spin on every bond,
which couples to the two spins at the ends of the bond,
    H = -J Σ_vertical σ_i σ_j + J Σ_horizontal σ_i σ_j,  σ = ±1,  K = J/kT.
The magnetic field acts on the magnetic spins alone. High-temperature series for their
zero-field susceptibility through K².
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
vertex = cell.add_site([0, 0])  # non-magnetic
horizontal = cell.add_site([1/2, 0])
vertical = cell.add_site([0, 1/2])

model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(vertex, horizontal, [0, 0], 1)
model.add_exchange(horizontal, vertex, [1, 0], 1)
model.add_exchange(vertex, vertical, [0, 0], -1)
model.add_exchange(vertical, vertex, [0, 1], -1)

# The order counts two powers of 1/T that belong to the field.
calc = glc.high_temperature(model, order=4, arithmetic="rational")
calc.add_observable("magnetic", glc.spin("z", weights=[0, 1, 1]))
chi = calc.run().susceptibility("magnetic").coefficients

data = {"T chi": [str(c) for c in chi[1:]]}
with open("result.json", "w") as f:
    json.dump(data, f)
