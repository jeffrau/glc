"""High-field Ising series, Eqs. (18), (20) and (21). One-particle spectral weights."""
import json

import glc

# With the field along x, the paper's transverse x and y become Sz and Sy.
probes = {"Sz": glc.spin("z"), "Sy": glc.spin("y"), "Sx": glc.spin("x")}


def weights(cell, order, points):
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5, field=[2, 0, 0])
    j = [[0, 0, 0], [0, 0, 0], [0, 0, -4]]  # Exchange in Pauli units.
    model.add_exchange(glc.neighbours(cell), j)
    calc = glc.high_field(model, order=order)
    calc.add_observable("mx", probes["Sx"])
    calc.add_excitations(momenta=points, evaluate_at=0.2)
    calc.add_dynamical_structure_factor(probes)
    return calc.run(threads=3)


# Reduced momenta give 0, π/2 and π along the chain.
line_q = [[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]]
line = weights(glc.unit_cell([1]), 10, line_q)
plane_q = [[0, 0, 0], [0.25, 0, 0], [0.25, 0.25, 0], [0.5, 0.25, 0], [0.5, 0.5, 0]]
plane = weights(glc.unit_cell([1, 0], [0, 1]), 4, plane_q)
data = dict(chain=line["dynamics"]["momenta"], square=plane["dynamics"]["momenta"],
            bands=plane["bands"])

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
