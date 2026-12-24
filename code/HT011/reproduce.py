import json, glc
outputs = {}
"""High-temperature series expansion for spin-1/2 Heisenberg models"""
from math import sqrt


# The exchange-ratio grid separates powers of the inequivalent triangle bonds.
data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
for name, j in [('triangle_-0.25', -0.25), ('triangle_0.5', 0.5), ('triangle_1', 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], j)
    limits = dict(max_clusters=1_500_000)
    calc = glc.high_temperature(model, order=9, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a = cell.add_site([0, 0])
for name, j in [('grid_tri_0', 0), ('grid_tri_1', 1), ('grid_tri_2', -1), ('grid_tri_3', 0.5),
 ('grid_tri_4', -0.5), ('grid_tri_5', 0.875), ('grid_tri_6', -0.875), ('grid_tri_7', 0.25),
 ('grid_tri_8', -0.25), ('grid_tri_9', 2)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], j)
    # Retain the original kernel cache to reuse repeated clusters.
    limits = dict(max_clusters=12_000_000, kernel_cache_bytes=1 * 1024**3)
    calc = glc.high_temperature(model, order=11, symmetry=True, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run(threads=6).to_dict()

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a = cell.add_site([0, 0])
for name, j in [('grid_tri_10', -2), ('grid_tri_11', 4)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], j)
    # Retain the original kernel cache to reuse repeated clusters.
    limits = dict(max_clusters=12_000_000, kernel_cache_bytes=1 * 1024**3)
    calc = glc.high_temperature(model, order=11, symmetry=True, limits=limits)
    data[name] = calc.run(threads=6).to_dict()

outputs["base"] = data

"""Square Heisenberg antiferromagnet, including the square limits of two-coupling series."""

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# The order-14 square lattice exceeds the default 100,000 clusters.
calc = glc.high_temperature(model, order=14, symmetry=True, limits=dict(max_clusters=14_000_000))
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=4)
outputs["square12"] = dict(C=r.heat_capacity().coefficients, chi=r.susceptibility('z').coefficients)

"""Anisotropic triangular Heisenberg susceptibility and its two lattice limits."""
from math import sqrt

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2)
a = cell.add_site([0, 0])
spin = glc.spin("z")
grid = {}
# J = 1 on two axes. Ten nonzero J′ values and the chain fix degree ten.
for j in [0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 2, -2]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], j)
    # Large anisotropic grids exceed the default cluster cap. Cache repeated traces.
    limits = dict(max_clusters=90_000_000, kernel_cache_bytes=1024**3)
    calc = glc.high_temperature(model, order=12, symmetry=True, limits=limits)
    calc.add_observable("spin", spin)
    # Tχ drops the constant zero of χ. Keep J′ = 0 for a prediction.
    grid[str(j)] = calc.run(threads=16).susceptibility("spin").coefficients[1:]

# J = 0 leaves independent chains. Use the same unit exchange as HT033.
chain = glc.model()
a = chain.add_spin(0.5)
chain.add_exchange(a, a, [1], 1)
calc = glc.high_temperature(chain, order=24, symmetry=True)
calc.add_observable("spin", spin)
line = calc.run(threads=4).to_dict()["series"]

# J′ = 0 leaves a square lattice. Exchange −4 gives HT005's exact series units.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2)
cell.add_site([0, 0])
square = glc.model(cell, spin=0.5)
square.add_exchange(glc.neighbours(cell), -4)
# The order-13 square calculation also exceeds the default cluster allowance.
calc = glc.high_temperature(square, order=13, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=7_000_000))
calc.add_observable("spin", spin)
plane = calc.run(threads=6).to_dict()["series"]

outputs["triangle"] = dict(grid=grid, chain=line, square=plane)

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
