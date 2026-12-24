"""Series expansions for the zero-temperature transverse Ising model"""
import json

import glc

# Use four workers per field point to reproduce the derivative sweep.
data = {}
# The chain uses Pauli matrices. In the two planar lattices the longitudinal
# field couples to Sz instead. The transverse field in both conventions is +2 Sx.
z = [0, 0, 1]
# Preserve the larger cluster budget for the long field-derivative series.
limits = dict(max_clusters=2_000_000)
steps = sorted(set(range(-6, 7)) | set(range(-12, 13, 2)))
for name, order, scale, denominator in [
    ("tf_chain", 20, 2, 512), ("tf_square", 16, 1, 256), ("tf_triangle", 14, 1, 128)
]:
    cell = glc.unit_cell([1]) if name == "tf_chain" else glc.unit_cell([1, 0], [0, 1])
    a = cell.add_site([0])
    j = [[0, 0, 0], [0, 0, 0], [0, 0, -scale**2]]
    algorithm = "rectangles" if name == "tf_square" else "clusters"
    for i in steps:
        model = glc.model(cell, spin=0.5, field=[-2, 0, scale*i/denominator])
        model.add_exchange(glc.neighbours(cell), j)
        if name == "tf_triangle":
            model.add_exchange(a, a, [1, -1], j)  # Third direction in lattice coordinates.

        # Take the derivative on the +z branch, which is metastable at negative field.
        calc = glc.ising(model, order=order, axes=[z], algorithm=algorithm, limits=limits,
                         reference_branch="formal" if i < 0 else None)
        calc.add_observable("spin", glc.spin(z))
        data[f"{name}_h{denominator}_{i}"] = calc.run(threads=4).to_dict()
        if i == 0:
            if name != "tf_chain":
                data[name] = calc.run().to_dict()  # Zero-field control.
            # Independent direct susceptibility for the first few orders.
            control = glc.ising(model, order=4, axes=[z], limits=limits)
            control.add_observable("spin", glc.spin(z))
            control.add_static_response(glc.spin([0, 0, -scale]), kind="field")
            key = name if name == "tf_chain" else "field_" + name
            data[key] = control.run(threads=4).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
