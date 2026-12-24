"""J1-J2 model: First-order phase transition versus deconfinement of spinons"""
import json

import glc

data = {}
# One four-spin plaquette per primitive cell.
cell = glc.unit_cell([0, 2, 0], [2, 1, 0], [0, 0, 2], dimension=2, coordinates="fractional")
positions = [[-0.125, -0.25], [-0.375, 0.25], [0.125, 0.25], [0.375, -0.25]]
sites = [cell.add_site(p) for p in positions]
for label, j in [(25, 0.25), (45, 0.45)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    model.add_exchange(glc.neighbours(cell, shell=2), j)
    # Keep the plaquette cluster allowance, with small batches and sparse
    # wave functions to bound the working set for four excitation levels.
    limits = dict(max_clusters=5_000_000, worker_batch_size=10)
    calc = glc.local_product(model, order=5, blocks=[sites], block_origins=[[0, 0]],
                             symmetry=True, wave_storage="sparse", limits=limits)
    calc.add_excitations(levels=[[1, 2, 3, 4]])
    data[f"primitive_{label}"] = calc.run(threads=12).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
