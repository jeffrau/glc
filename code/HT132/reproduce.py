"""Kawasaki and Tahir-Kheli, Phys. Rev. B 17, 2245 (1978). Diluted Heisenberg paramagnets.

The model of Sec. II with site dilution is
    H = -Σ_ij J c_i c_j S_i·S_j,
where c_i = 1 on an occupied site and 0 on an empty one. The sum counts each nearest-neighbour
pair twice, so a bond contributes -2J S·S. J = 1 and S = 1/2 on the three cubic lattices.

Two parts of the paper are calculated:
  - the second and fourth frequency moments of the spin correlations at infinite temperature,
    for concentrations c = 1, 2/3 and 1/2, exactly from commutators with H,
  - the energy of the undiluted magnet in powers of β, which fixes its second moment at
    finite temperature.
"""
import json
import numpy as np
import glc

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -2)
    data[name] = glc.high_temperature(model, order=5).run().energy.coefficients

    # At infinite temperature all states of a site are equally likely. With two spin states and
    # the rest without a spin, a site is occupied with probability c = 2/states. This is the
    # average over empty sites at concentration c.
    for states in [2, 3, 4]:
        spin = {"x": np.pad([[0, 1/2], [1/2, 0]], (0, states-2)).tolist(),
                "y": np.pad([[0, -1j/2], [1j/2, 0]], (0, states-2)).tolist(),
                "z": np.pad([[1/2, 0], [0, -1/2]], (0, states-2)).tolist()}
        model = glc.model(glc.unit_cell(*vectors))
        site = model.add_local(np.zeros((states, states)).tolist(), spin, [0, 0, 0])
        for axis in "xyz":
            model.add_product(glc.neighbours(model.cell), axis, axis, -2)

        calc = glc.frequency_moments(model, order=4)
        calc.add_observable("z", glc.operator(site, "z"))
        result = calc.run()
        for i in [1, 2]:
            # k = (i/4) b1, with b1 the first reciprocal lattice vector. The moments are per
            # lattice site, occupied or not.
            moments = result.frequency_moments("z", momentum=[i/4, 0, 0], per="cell")
            data[f"{states},{name},{i}"] = moments.real[::2]

with open("result.json", "w") as f:
    json.dump(data, f)
