"""XYZ chain, Eq. (3). J=1 with single-ion anisotropy and a longitudinal field."""
import json

import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
data = {}
for spins, delta, axial, h, D in [([0.5, 1, 1.5, 2], 0.5, 0.75, 0.25, -0.5),
                                  ([1, 1.5], -0.25, -1.5, 0.75, 1)]:
    for spin in spins:
        r = spin * (spin + 1)  # The paper uses S/√[S(S+1)].
        J = [[(1+delta)/r, 0, 0], [0, (1-delta)/r, 0], [0, 0, axial/r]]
        size = int(2 * spin + 1)
        onsite = [[0] * size for _ in range(size)]
        for i in range(size):
            m = spin - i  # Descending Sz basis.
            onsite[i][i] = D * m**2 / r - h * m / r**0.5
        model = glc.model(cell, spin=spin)
        model.set_onsite(a, onsite)
        model.add_exchange(a, a, [1], J)
        result = glc.high_temperature(model, order=4).run(threads=3)  # F through β³.
        data[f"{spin},{delta},{axial},{h},{D}"] = result.log_partition().coefficients

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
