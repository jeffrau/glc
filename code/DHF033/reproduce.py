"""Two-chain spin ladder with frustrating second-neighbor interactions"""
import json

import glc

# Separate the long vacuum series from the shorter one-triplet series at each coupling.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
# Sparse waves limit storage for the excited-state amplitudes.
# Keep the original memory allowance for the local wave functions.
limits = dict(max_local_workspace_bytes=12 * 1024**3)
calc = glc.local_product(model, order=13, blocks=[[a, b]], wave_storage="sparse", limits=limits)
calc.add_excitations(momenta=[])
data['rung_y0_5'] = calc.run().to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, j in [('rung_y1_5', 0.2), ('rung_y2_5', 0.4), ('rung_y3_5', 0.6), ('rung_y4_5', 0.8)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(a, a, [1], 1)
    model.add_exchange(b, b, [1], 1)
    model.add_exchange(a, b, [1], j)
    model.add_exchange(b, a, [1], j)
    # Sparse waves limit storage for the excited-state amplitudes.
    # Keep the original memory allowance for the local wave functions.
    limits = dict(max_local_workspace_bytes=12 * 1024**3)
    calc = glc.local_product(model, order=13, blocks=[[a, b]], wave_storage="sparse", limits=limits)
    calc.add_excitations(momenta=[])
    data[name] = calc.run().to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
# The long ladder series requires the engine's vacuum bridge certificate.
# Keep the original memory allowance for the local wave functions.
limits = dict(max_local_workspace_bytes=12 * 1024**3, require_vacuum_bridge=True)
calc = glc.local_product(model, order=23, blocks=[[a, b]], limits=limits)
data['vac23_rung_y0_5'] = calc.run().to_dict()

cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, j in [('vac23_rung_y1_5', 0.2), ('vac23_rung_y2_5', 0.4), ('vac23_rung_y3_5', 0.6),
 ('vac23_rung_y4_5', 0.8)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(a, a, [1], 1)
    model.add_exchange(b, b, [1], 1)
    model.add_exchange(a, b, [1], j)
    model.add_exchange(b, a, [1], j)
    # The long ladder series requires the engine's vacuum bridge certificate.
    # Keep the original memory allowance for the local wave functions.
    limits = dict(max_local_workspace_bytes=12 * 1024**3, require_vacuum_bridge=True)
    calc = glc.local_product(model, order=23, blocks=[[a, b]], limits=limits)
    data[name] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
