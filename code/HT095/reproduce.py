"""Rushbrooke and Wood, Mol. Phys. 6, 409 (1963). Heisenberg antiferromagnet.

    H = 2|J| Σ_<ij> S_i·S_j,  |J| = 1,  spin 1/2 and 1,
on the simple cubic and bcc lattices. High-temperature series for the staggered susceptibility
per spin, the response of Σ_A Sᶻ - Σ_B Sᶻ to the field that couples to it. A and B are the
two sublattices. Through order six in |J|/kT beyond the Curie law.
"""
import json
import glc

# Primitive vectors of sublattice A, and the position of a B site.
lattices = {
    "sc":  ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [1, 0, 0]),
    "bcc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1/2, 1/2, 1/2]),
}

data = {}
for name, (vectors, B) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    cell.add_site(B)
    for spin in [0.5, 1]:
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), 2)
        # The order counts two powers of β that belong to the field.
        calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs")
        calc.add_observable("staggered", glc.spin("z", weights=[1, -1]))
        data[f"{name},{spin}"] = calc.run().susceptibility("staggered").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
