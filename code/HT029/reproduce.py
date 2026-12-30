"""Bernu and Lhuillier, Phys. Rev. Lett. 114, 057201 (2015), Supplemental Material, Sec. III.

Spin-1/2 Heisenberg model on the kagome lattice in a field, Eqs. (8) and (24),
    H = 2 Σ_ij J_ij S_i·S_j - h Σ_i Sᶻ_i,
with exchange J1 between first neighbours, J2 between second neighbours and Jd between
third neighbours across a hexagon. High-temperature series for ln Z per spin and for its
second and fourth derivatives with respect to h at h = 0.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for r in [[0, 0], [1/2, 0], [0, 1/2]]:
    cell.add_site(r)
# Third neighbours are either across a hexagon (3 bonds per cell) or along a line (6 per cell).
across, = [group.members for group in glc.neighbour_classes(cell, 3) if len(group.members) == 3]
bonds = [glc.neighbours(cell), glc.neighbours(cell, 2), across]

# At each order in β the series is a polynomial in the exchanges. Runs at enough values of
# (J1, J2, Jd) fix it. Models with fewer exchanges reach higher orders.
runs = [(8, (1, J2, Jd)) for J2 in range(9) for Jd in range(9 - J2)]
two = [(1, 1), (1, -1), (2, 1), (2, -1)]
more = [(1, 2), (1, -2), (3, 1), (3, -1)]
runs += [(9, (J1, J2, 0)) for J1, J2 in two]
runs += [(9, (J1, 0, Jd)) for J1, Jd in two + more]
runs += [(9, (0, J2, Jd)) for J2, Jd in two + more]
runs += [(12, (1, 0, 0)), (12, (0, 1, 0)), (13, (0, 0, 1))]

data = []
for order, couplings in runs:
    model = glc.model(cell, spin=0.5)
    for J, group in zip(couplings, bonds):
        if J:
            model.add_exchange(group, 2*J)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=order, field_order=4, symmetry=True,
                                arithmetic="rational", limits={"max_clusters": 8_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data.append({"order": order, "J": couplings,
                 "0": result.log_partition().coefficients_text,
                 "2": result.field_derivative("Sz", 2).coefficients_text,
                 "4": result.field_derivative("Sz", 4).coefficients_text})

with open("result.json", "w") as f:
    json.dump(data, f)
