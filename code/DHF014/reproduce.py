"""Shastry–Sutherland lattice, Tables I and III. Néel expansion in units of edge J′."""
import json

import glc

# Pair the two parallel spins on each diagonal. The eight edges connect opposite axes.
cell = glc.unit_cell([2, 0, 0], [1, 1, 0], [0, 0, 3], dimension=2, coordinates="fractional")
a, b, c, d = [cell.add_site(p) for p in ([0, 0], [0.5, 0], [0.5, 0.5], [1, -0.5])]
edges = glc.neighbours(cell)
signs = [1, 1, -1, -1]
axes = [[0, 0, s] for s in signs]
moment = glc.spin("z", weights=signs)  # ⟨Sz₀ + Sz₁ − Sz₂ − Sz₃⟩/4 per spin.

# Higher orders require more cluster representatives and kernel memory.
# Raise both limits above the defaults of 100,000 representatives and 64 MiB.
limits = dict(max_clusters=8_000_000, kernel_cache_bytes=2 * 1024**3)

data = {}
for ratio in [1.25, 1.4]:  # J/J′
    dimer, edge = ratio, 1
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], dimer)
    model.add_exchange(c, d, [0, 0], dimer)
    model.add_exchange(edges, edge)
    calc = glc.ising(model, axes=axes, order=10, algorithm="sites", symmetry=True, limits=limits)
    calc.add_observable("ms", moment)
    result = calc.run()
    data[str(ratio)] = dict(energy=result.energy.coefficients,
                            moment=result.expectation("ms").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
