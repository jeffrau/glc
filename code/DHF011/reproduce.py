"""Convergent expansions for properties of the Heisenberg model for CaV4O9"""
import json

import glc

# Use the full-basis controls to check the reduced plaquette hopping coefficients.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(b, c, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(d, a, [0, 0], 1)
model.add_exchange(c, a, [1, 0], 1)
model.add_exchange(d, b, [0, 1], 1)
calc = glc.local_product(model, order=2, blocks=[[a, b, c, d]])
calc.add_excitations()
# Distribute independent clusters across workers.
data['cavo_0'] = calc.run(threads=2).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(b, c, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(d, a, [0, 0], 1)
model.add_exchange(c, a, [1, 0], 1)
model.add_exchange(d, b, [0, 1], 1)
# Compare with the unpruned finite basis in this control calculation.
limits = dict(local_graphs=False, compact_states=False, selection_rules=False)
calc = glc.local_product(model, order=2, blocks=[[a, b, c, d]], limits=limits)
calc.add_excitations()
# Distribute independent clusters across workers.
data['cavo_0_full'] = calc.run(threads=2).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
for name, j in [('cavo_0.4', 0.4), ('cavo_0.5', 0.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(b, c, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(d, a, [0, 0], 1)
    model.add_exchange(a, c, [0, 0], j)
    model.add_exchange(b, d, [0, 0], j)
    model.add_exchange(c, a, [1, 0], 1)
    model.add_exchange(b, a, [1, 0], j)
    model.add_exchange(c, d, [1, 0], j)
    model.add_exchange(d, b, [0, 1], 1)
    model.add_exchange(c, b, [0, 1], j)
    model.add_exchange(d, a, [0, 1], j)
    calc = glc.local_product(model, order=2, blocks=[[a, b, c, d]])
    calc.add_excitations()
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=2).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c, d = [cell.add_site([0, 0]) for _ in range(4)]
for name, j in [('cavo_0.4_full', 0.4), ('cavo_0.5_full', 0.5)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(b, c, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(d, a, [0, 0], 1)
    model.add_exchange(a, c, [0, 0], j)
    model.add_exchange(b, d, [0, 0], j)
    model.add_exchange(c, a, [1, 0], 1)
    model.add_exchange(b, a, [1, 0], j)
    model.add_exchange(c, d, [1, 0], j)
    model.add_exchange(d, b, [0, 1], 1)
    model.add_exchange(c, b, [0, 1], j)
    model.add_exchange(d, a, [0, 1], j)
    # Compare with the unpruned finite basis in this control calculation.
    limits = dict(local_graphs=False, compact_states=False, selection_rules=False)
    calc = glc.local_product(model, order=2, blocks=[[a, b, c, d]], limits=limits)
    calc.add_excitations()
    # Distribute independent clusters across workers.
    data[name] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
