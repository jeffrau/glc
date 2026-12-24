"""High order perturbation theory for spectral densities of multi-particle excitations: S=1/2 two-leg Heisenberg ladder"""
import json

import glc

# Expand the energy about isolated rungs. The two leg exchanges carry the series parameter.
data = {}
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
data['rung_y0_5'] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
