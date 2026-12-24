"""A Comparative Study of the Magnetization Process of Two-Dimensional Antiferromagnets"""
import json

import glc

# Opposite signs select the staggered moment in the two-sublattice cell.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b = [cell.add_site([0, 0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(a, b, [-1, 0], 1)
model.add_exchange(a, b, [0, -1], 1)
axes = [[0, 0, 1], [0, 0, -1]]  # Local quantization axes in site order.
limits = dict(max_clusters=1_500_000)
calc = glc.ising(model, order=4, axes=axes, algorithm='sites', limits=limits)
calc.add_observable("spin", glc.spin("z"))
calc.add_excitations(levels=[[1], []])
data['neel_honeycomb'] = calc.run().to_dict()

cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [0, 0, 1], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0], [0.5, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
axes = [[0, 0, 1], [0, 0, -1]]  # Local quantization axes in site order.
# Retain the original kernel cache to reuse repeated clusters.
limits = dict(max_clusters=1_500_000, kernel_cache_bytes=512 * 1024**2)
calc = glc.ising(model, order=10, axes=axes, algorithm='sites', symmetry=True, limits=limits)
calc.add_observable("spin", glc.spin("z", weights=[1, -1]))
calc.add_excitations(momenta=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0]], evaluate_at=0.2)
data['neel_square_sites'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c = [cell.add_site([0, 0]) for _ in range(3)]
model = glc.model(cell, spin=0.5, field=[0, 0, 1.5])
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(a, b, [-1, 0], 1)
model.add_exchange(a, b, [-1, -1], 1)
model.add_exchange(b, c, [0, 0], 1)
model.add_exchange(b, c, [-1, 0], 1)
model.add_exchange(b, c, [-1, -1], 1)
model.add_exchange(c, a, [2, 1], 1)
model.add_exchange(c, a, [1, 1], 1)
model.add_exchange(c, a, [1, 0], 1)
axes = [[0, 0, 1], [0, 0, 1], [0, 0, -1]]  # Local quantization axes in site order.
calc = glc.ising(model, order=4, axes=axes, algorithm='sites')
calc.add_observable("spin", glc.spin("z"))
calc.add_excitations()
data['uud_layer'] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
