"""High-temperature series expansions for the (2+1)-dimensional Ising model"""
import json
from math import sqrt

import glc

# The largest energy orders use the widest worker teams.
data = {}
# Pauli normalization gives -4 Sx Sx and a transverse field of 2 Sz.
j = [[-4, 0, 0], [0, 0, 0], [0, 0, 0]]
# The largest energy orders need more than the default cluster allowance.
limits = dict(max_clusters=30_000_000, kernel_cache_bytes=2 * 1024**3)
for name, order, workers in [("pauli_square", 13, 10), ("pauli_tri", 11, 16)]:
    if name == "pauli_square":
        cell = glc.unit_cell([1, 0], [0, 1])
    else:
        cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 1],
                             dimension=2, coordinates="fractional")
    a = cell.add_site([0, 0])
    for h in range(3):
        model = glc.model(cell, spin=0.5, field=[2*h, 0, 2])
        model.add_exchange(glc.neighbours(cell), j)
        # Field samples independently check the leading response coefficients.
        calc = glc.ising(model, order=4, axes=[[0, 0, 1]], symmetry=True, limits=limits)
        data[f"{name}_h{h}"] = calc.run(threads=5).to_dict()
        if h:
            continue

        # The gap, susceptibility and energy reach different orders.
        settings = [(name, order, 8), (name + "_chi", 12 if order == 11 else 13, 8),
                    (name + "_E", order+1, 5), ("field_" + name + "_E", order+3, workers)]
        if name == "pauli_tri":
            settings.append(("field_pauli_tri", 12, 10))
        for key, n, threads in settings:
            calc = glc.ising(model, order=n, axes=[[0, 0, 1]], algorithm="sites",
                             symmetry=True, limits=limits)
            if key.endswith("_chi"):
                calc.add_static_response(glc.spin([-2, 0, 0]), kind="field")
            elif not key.endswith("_E"):
                calc.add_excitations(momenta=[[0, 0, 0]])
            data[key] = calc.run(threads=threads).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
