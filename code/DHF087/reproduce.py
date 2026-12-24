"""Diamond Ising chain. In units of 2h the expansion variable is J/(2h)."""
import json
import glc

cell = glc.unit_cell([1])
a, b, c = [cell.add_site([0]) for _ in range(3)]
data = {}
for name, sign, order in [('tfim_diamond', 1, 12), ('tfim_flux', -1, 14)]:
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    for site, shift, weight in [(a, 0, 1), (a, 1, 1), (c, 0, sign), (c, 1, 1)]:
        model.add_exchange(site, b, [shift], [[4*weight, 0, 0], [0, 0, 0], [0, 0, 0]])
    calc = glc.high_field(model, order=order, limits=dict(max_clusters=5_000_000))
    calc.add_excitations()
    data[name] = calc.run(threads=8).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
