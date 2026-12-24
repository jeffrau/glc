"""Kitaev bilayer with aligned layers. Test localization away from Γ."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = [cell.add_site([0, 0]) for _ in range(2)]
b = [cell.add_site([0, 0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
for pair in (a, b):
    model.add_exchange(*pair, [0, 0], 1)  # Interlayer JH sets the energy unit.
for axis, shift in enumerate(([0, 0], [1, 0], [0, 1])):
    exchange = [[0]*3 for _ in range(3)]
    exchange[axis][axis] = -1  # Ferromagnetic JK on the same bond in both layers.
    for left, right in zip(a, b):
        model.add_exchange(left, right, shift, exchange)

calc = glc.local_product(model, blocks=[a, b], order=2)
calc.add_excitations()
result = calc.run(threads=2)
bands = result.band_branches([[0, 0], [0.5, 0], [1/3, -1/3], [0.17, 0.31]])
with open("result.json", "w") as f:
    json.dump(bands, f, allow_nan=False)
