import json
outputs = {}
"""Orthogonal dimers, Table II. Néel expansion with dimer J=1 and edge J′ variable."""
import json

import glc

# Pair the two parallel spins on each diagonal. The eight edges connect opposite axes.
cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(p) for p in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
edges = glc.neighbours(cell)
signs = [1, 1, -1, -1]
axes = [[0, 0, s] for s in signs]
moment = glc.spin("z", weights=signs)  # ⟨Sz₀ + Sz₁ − Sz₂ − Sz₃⟩/4 per spin.

data = {}
for ratio in [0.7, 0.8, 1, 2]:  # J′/J
    dimer, edge = 1, ratio
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], dimer)
    model.add_exchange(c, d, [0, 0], dimer)
    model.add_exchange(edges, edge)
    calc = glc.ising(model, axes=axes, order=9, algorithm="sites")
    calc.add_observable("ms", moment)
    result = calc.run(threads=2)
    data[str(ratio)] = dict(energy=result.energy.coefficients,
                            moment=result.expectation("ms").coefficients)

outputs["base"] = data

"""Orthogonal dimers, finite-temperature series in Table III. Set the strong exchange to 1."""
import json

import glc

cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
edges = glc.neighbours(cell)
data = {}
order = 10
# Enough values to resolve the full polynomial in x = J′/J at each thermal order.
for x in range(order + 1):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    model.add_exchange(c, d, [0, 0], 1)
    model.add_exchange(edges, x)
    # Order ten needs more symmetry orbits than the default 100,000.
    calc = glc.high_temperature(model, order=order, arithmetic="rational", symmetry=True,
                                limits=dict(max_clusters=1_500_000))
    calc.add_observable("magnetization", glc.spin("z"))
    data[x] = calc.run(threads=4).to_dict()  # Distribute the thermal traces across workers.

outputs["thermal"] = data

"""Triplet expansion on orthogonal dimers. Momenta in Table I use the dimer centres."""
import json

import glc

cell = glc.unit_cell([1, 1, 0], [-1, 1, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
# Order each dimer in the positive direction of its axis.
a, b = cell.add_site([-0.5, 0]), cell.add_site([0.5, 0])
c, d = cell.add_site([1, -0.5]), cell.add_site([1, 0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(c, d, [0, 0], 1)
model.add_exchange(glc.neighbours(cell), 1)  # Eight weak edges between dimers.

# The tenth-order unsymmetrized calculation enumerated 242,754 supports.
calc = glc.local_product(model, order=10, blocks=[[a, b], [c, d]],
                         block_origins=[[0, 0], [1, 0]], limits=dict(max_clusters=500_000))
calc.add_excitations()
result = calc.run(threads=8)  # Share the one-triplet calculations across workers.
outputs["triplet"] = result.to_dict()

with open("result.json", "w") as f:
    json.dump(outputs, f, allow_nan=False)
