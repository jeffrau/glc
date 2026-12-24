"""Strong-Coupling Expansions for Multiparticle Excitations: Continuum and Bound States"""
import json

import glc


cell = glc.unit_cell([1])
a, b = [cell.add_site([0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
limits = dict(max_local_workspace_bytes=16 * 1024**3, worker_batch_size=16)
calc = glc.local_product(model, order=11, blocks=[[a, b]], wave_storage="sparse", limits=limits)
calc.add_two_particle()
with open("result.json", "w") as f:
    json.dump(calc.run(threads=4).to_dict(), f, allow_nan=False)
