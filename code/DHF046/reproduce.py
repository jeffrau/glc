"""Table I. Honeycomb Kitaev bilayers in units of the interlayer exchange."""
import json

import glc

cell = glc.unit_cell([1, 0], [0, 1])
# Each vertical dimer contains one spin in each layer. Only Γ is needed.
a = [cell.add_site([0, 0]) for _ in range(2)]
b = [cell.add_site([0, 0]) for _ in range(2)]
data = {}
for stacking, upper in {"AA": "xyz", "AB": "yzx", "AC": "xzy"}.items():
    model = glc.model(cell, spin=0.5)
    for left, right in [a, b]:
        model.add_exchange(left, right, [0, 0], 1)
    for layer, axes in enumerate(("xyz", upper)):
        for shift, axis in zip(([0, 0], [1, 0], [0, 1]), axes, strict=True):
            # Only the selected Kitaev component couples, ferromagnetically.
            exchange = [[0] * 3 for _ in range(3)]
            i = "xyz".index(axis)
            exchange[i][i] = -1
            model.add_exchange(a[layer], b[layer], shift, exchange)

    # Group 512 clusters for kernel reuse and share the order-nine work across eight threads.
    calc = glc.local_product(model, blocks=[a, b], order=9, limits=dict(worker_batch_size=512))
    calc.add_excitations()
    result = calc.run(threads=8)
    gamma, = result.band_branches([[0, 0]])
    data[stacking] = dict(energy=result.energy_per_cell.coefficients, gamma=gamma)  # Two dimers.

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
