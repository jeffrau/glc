"""Series Expansions for Excited States of Quantum Lattice Models"""
import json

import glc

# The high-field one-particle calculation gives hopping by separation along the chain.
data = {}
cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[0, 0, 1])
model.add_exchange(glc.neighbours(cell), [[2, 0, 0], [0, 0, 0], [0, 0, 0]])
limits = dict(max_clusters=1_000_000)
calc = glc.high_field(model, order=11, limits=limits)
calc.add_excitations(momenta=[[0, 0, 0], [0.125, 0, 0], [0.25, 0, 0], [0.375, 0, 0], [0.5, 0, 0]])
data['tf_chain_gap'] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
