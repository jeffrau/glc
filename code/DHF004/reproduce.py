"""Various series expansions for the bilayer S=1/2 Heisenberg antiferromagnet"""
import json

import glc

# The staggered response changes sign between layers and between in-plane sublattices.
data = {}
cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(x) for x in [[0, 0], [0.5, 0.5], [0, 0, 0.25], [0.5, 0.5, 0.25]]]
for name, j in [('bilayer_0', 0.5), ('bilayer_1', 1), ('bilayer_2', 1.5), ('bilayer_3', 2.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(a, b, [-1, -1], 1)
    model.add_exchange(a, b, [0, -1], 1)
    model.add_exchange(a, b, [-1, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(c, d, [-1, -1], 1)
    model.add_exchange(c, d, [0, -1], 1)
    model.add_exchange(c, d, [-1, 0], 1)
    model.add_exchange(a, c, [0, 0], j)
    model.add_exchange(b, d, [0, 0], j)
    axes = [[0, 0, 1], [0, 0, -1], [0, 0, -1], [0, 0, 1]]  # Local quantization axes in site order.
    # Allow more than 100,000 clusters at this order.
    # Retain the original kernel cache to reuse repeated clusters.
    limits = dict(max_clusters=8_000_000, kernel_cache_bytes=2 * 1024**3)
    calc = glc.ising(model, order=10, axes=axes, algorithm='sites', symmetry=True, limits=limits)
    calc.add_observable("spin", glc.spin("z", weights=[1, -1, -1, 1]))
    calc.add_excitations()
    data[name] = calc.run().to_dict()

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0], [0, 0, 0.25]]]
for name, j, order in [('grid_layer_0', 0, 11), ('grid_layer_1', 1, 11), ('grid_layer_2', -1, 11),
 ('grid_layer_3', 0.5, 11), ('grid_layer_4', -0.5, 11), ('grid_layer_5', 0.875, 11),
 ('grid_layer_6', -0.875, 11), ('grid_layer_7', 0.25, 11), ('grid_layer_8', -0.25, 11),
 ('grid_layer_9', 0.75, 11), ('grid_layer_10', -0.75, 10)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], j)
    model.add_exchange(a, a, [0, 1], j)
    model.add_exchange(b, b, [1, 0], j)
    model.add_exchange(b, b, [0, 1], j)
    model.add_exchange(a, b, [0, 0], 1)
    # Allow more than 100,000 clusters at this order.
    limits = dict(max_clusters=1_500_000)
    calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b = [cell.add_site([0, 0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(a, a, [1, 0], 1)
model.add_exchange(b, b, [1, 0], 1)
model.add_exchange(a, a, [0, 1], 1)
model.add_exchange(b, b, [0, 1], 1)
# Allow more than 100,000 clusters at this order.
# Batch equivalent supports together to reuse finite-cluster solutions.
# Keep the original memory allowance for the local wave functions.
limits = dict(worker_batch_size=4096, max_local_workspace_bytes=14 * 1024**3, max_clusters=5_000_000)
calc = glc.local_product(model, order=11, blocks=[[a, b]], limits=limits)
calc.add_excitations()
calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5, 0.5])
# Distribute independent clusters across workers.
data['dimer_bilayer_1'] = calc.run(threads=14).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
for name, j in [('bilayer_0_chi_perp_sites', 0.5), ('bilayer_1_chi_perp_sites', 1),
 ('bilayer_2_chi_perp_sites', 1.5), ('bilayer_3_chi_perp_sites', 2.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(a, b, [-1, -1], 1)
    model.add_exchange(a, b, [0, -1], 1)
    model.add_exchange(a, b, [-1, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(c, d, [-1, -1], 1)
    model.add_exchange(c, d, [0, -1], 1)
    model.add_exchange(c, d, [-1, 0], 1)
    model.add_exchange(a, c, [0, 0], j)
    model.add_exchange(b, d, [0, 0], j)
    axes = [[0, 0, 1], [0, 0, -1], [0, 0, -1], [0, 0, 1]]  # Local quantization axes in site order.
    # Allow more than 100,000 clusters at this order.
    # Retain the original kernel cache to reuse repeated clusters.
    limits = dict(max_clusters=8_000_000, kernel_cache_bytes=1 * 1024**3)
    calc = glc.ising(model, order=9, axes=axes, algorithm='sites', limits=limits)
    calc.add_static_response(glc.spin([-1, 0, 0]))
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=14).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
