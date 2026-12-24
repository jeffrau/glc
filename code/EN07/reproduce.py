"""Right-angle corner entropies in Figs. 4 and 6. GLC order n = 2 ell - 2."""
import json

import glc

steps = [[1, 0], [0, 1]]
cuts = [([1, 0], 0.5), ([0, 1], 0.5)]
data = {}
for name, cutoff in [("H1", 4), ("H2", 4), ("D7", 4)]:
    model = glc.model(glc.unit_cell(*steps))
    if name == "H1":
        # Both layers share a cell. Divide Eq. (5) by four to use spin operators.
        top, bottom = [model.add_spin(0.5, [0, 0]) for _ in range(2)]
        model.add_exchange(top, bottom, [0, 0], [[5.46, 0, 0], [0, 5.46, 0], [0, 0, 0]])
        for layer in [top, bottom]:
            for step in steps:
                model.add_exchange(layer, layer, step, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    else:
        D = 5.625 if name == "H2" else 7.0
        s = model.add_spin(1, [0, 0], onsite=[[D, 0, 0], [0, 0, 0], [0, 0, D]])
        for step in steps:
            model.add_exchange(s, s, step, 1)

    # The real iteration stalls in one bilayer sector at ell = 3.
    limits = {"thermal_real_arithmetic": False, "nlce_max_iterations": 1500} if name == "H1" else None
    calc = glc.nlce(model, ground_state=True, order=cutoff, limits=limits,
                    expansion=glc.rectangles(ordering="arithmetic"))
    indices = [1, 1.5] if name == "D7" else [1, 1.5, 2, 3]
    corner = glc.renyi_entropy(calc, planes=cuts, indices=indices, threads=1)
    data[name] = [[n, a, corner.entropy(a).at_order(n)[0]]
                  for n in range(2, cutoff + 1) for a in indices]

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
