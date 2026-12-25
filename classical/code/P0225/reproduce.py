"""Gerber, J. Phys. A 8, 1788 (1975), Tables 1 and 2 and Eq. (1.17).

Classical Heisenberg model with a different exchange for each spin component, Eq. (1.2),
    -βH = K Σ_<ij> (g_x sˣ_i sˣ_j + g_y sʸ_i sʸ_j + g_z sᶻ_i sᶻ_j),  |s| = 1,
on the fcc, bcc and simple cubic lattices. Series in K for the free energy and the uniform
susceptibility. The paper gives them for any g. They are calculated here for a few choices.
"""
import json
import glc
import glc.experimental as ex

lattices = {
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
# (g_x, g_y, g_z)
couplings = [(1, 2, -3), (1, 2, 4), (1, 1, 1), (2, 1, -4), (1, 1, 3),
             (1, 0, 3), (2, 3, 5), (1, -4, 5), (1, 3, 4)]

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    models = []
    for gx, gy, gz in couplings:
        model = glc.model(cell, spin=glc.classical_heisenberg())
        model.add_exchange(glc.neighbours(cell), [[-gx, 0, 0], [0, -gy, 0], [0, 0, -gz]])
        models.append(model)

    # log Z per site through K¹⁰, for every choice of g.
    log_Z = []
    for model in models:
        result = ex.renormalized_high_temperature(model, order=10, arithmetic="rational").run()
        log_Z.append([str(c) for c in result.log_partition().coefficients])

    # Susceptibility along each axis for g = (1, 2, -3). The order counts two powers of 1/T
    # that belong to the field, so 5 gives the paper's last order, K³.
    chi = {}
    for axis in "xyz":
        calc = ex.renormalized_high_temperature(models[0], order=5, arithmetic="rational")
        calc.add_observable("S", glc.spin(axis))
        chi[axis] = [str(c) for c in calc.run().susceptibility("S").coefficients[1:]]

    data[lattice] = {"log Z": log_Z, "T chi": chi}

with open("result.json", "w") as f:
    json.dump(data, f)
