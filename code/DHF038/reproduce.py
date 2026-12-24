"""Fig. 3. Expand about square plaquettes in units of J′, at fixed J/J′."""
import json
import glc

cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 3], dimension=2)
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [1, 0], [1, 1], [0, 1])]
grid = {
    "susceptibility": [i / 10 for i in range(13)],
    "gap": [0, .0787, .1648, .24576, .3299, .41723, .49941, .58475, .66497,
            .74835, .83493, .91636, 1.00096, 1.0804, 1.16305, 1.24887, 1.32955],
}
data = {}
for name, ratios in grid.items():
    data[name] = {}
    for j in ratios:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        if j:
            model.add_exchange(b, d, [1, 0], j)
            model.add_exchange(c, a, [0, 1], j)
        order = 5 if name == "gap" else 4
        calc = glc.local_product(model, blocks=[[a, b, c, d]], order=order, symmetry=True)
        if name == "gap":
            calc.add_excitations()
            branch, = calc.run(threads=6).band_branches([[0, 0]])[0]["branches"]
            assert branch["multiplicity"] == 3
            series = branch["energy"]
        else:
            field = glc.spin("z", weights=[1, -1, 1, -1])
            calc.add_static_response(field, wavevector=[0, 0])
            series = calc.run(threads=6).static_response().susceptibility.coefficients
        data[name][str(float(j))] = series

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
