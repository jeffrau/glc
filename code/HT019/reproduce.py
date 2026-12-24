import json, glc
outputs = {}
"""High temperature series expansions of S=1/2 Heisenberg spin models: Algorithm to include magnetic field with optimized complexity"""
from math import sqrt


# Keep each lattice in its original unit cell. The final grids resolve the two exchange
# couplings.
data = {}
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
a, b = [cell.add_site(x) for x in [[0, 0, 0], [0.5, 0.5, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -1)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=7, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['bcc_1_uniform'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
a = cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1, 0, 0], 1)
model.add_exchange(a, a, [0, 1, 0], 1)
model.add_exchange(a, a, [0, 0, 1], 1)
model.add_exchange(a, a, [1, -1, 0], 1)
model.add_exchange(a, a, [1, 0, -1], 1)
model.add_exchange(a, a, [0, 1, -1], 1)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=7, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['fcc'] = calc.run().to_dict()

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=15)
calc.add_observable("spin", glc.spin("z"))
data['heisenberg_chain'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=7, symmetry=True)
calc.add_observable("spin", glc.spin("z"))
data['heisenberg_square'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b = [cell.add_site([0, 0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(a, b, [-1, 0], 1)
model.add_exchange(a, b, [0, -1], 1)
calc = glc.high_temperature(model, order=10)
calc.add_observable("spin", glc.spin("z"))
data['honeycomb'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1, 0], 1)
model.add_exchange(a, a, [0, 1], 1)
model.add_exchange(a, a, [1, 1], 0.5)
model.add_exchange(a, a, [1, -1], 0.5)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=7, symmetry=True, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['j1j2_square'] = calc.run().to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a, b, c = [cell.add_site([0, 0]) for _ in range(3)]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
model.add_exchange(a, b, [-1, 0], 1)
model.add_exchange(a, c, [0, 0], 1)
model.add_exchange(a, c, [0, -1], 1)
model.add_exchange(b, c, [0, 0], 1)
model.add_exchange(b, c, [1, -1], 1)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=10, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['kagome_1'] = calc.run().to_dict()

cell = glc.unit_cell([0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], dimension=3, coordinates="fractional")
a, b, c, d = [cell.add_site(x) for x in [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=8, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['pyrochlore'] = calc.run().to_dict()

cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [1, 0, 1], dimension=3, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0, 0, 0], [0.5, 0.5, 0]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), -1)
calc = glc.high_temperature(model, order=7)
calc.add_observable("spin", glc.spin("z"))
data['sc_1_uniform'] = calc.run().to_dict()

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

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=32, symmetry=True, limits=limits)
data['heat_heisenberg'] = calc.run().to_dict()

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

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
for name, j in [('grid_square_0', 0), ('grid_square_1', 1), ('grid_square_2', -1), ('grid_square_3', 0.5),
 ('grid_square_4', -0.5), ('grid_square_5', 0.875), ('grid_square_6', -0.875),
 ('grid_square_7', 0.25), ('grid_square_8', -0.25)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], j)
    model.add_exchange(a, a, [1, 1], j)
    limits = dict(max_clusters=1_500_000)
    calc = glc.high_temperature(model, order=8, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    data[name] = calc.run().to_dict()

outputs["base"] = data

"""Uniform spin-½ Heisenberg chain at J = 1. Ref. 30, Chain."""


model = glc.model()
site = model.add_spin(0.5)
model.add_exchange(site, site, [1], 1)
# Two field derivatives and one division by β give χ through β¹⁹.
calc = glc.high_temperature(model, order=20, symmetry=True, arithmetic="rational")
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=2)

outputs["chain"] = r.susceptibility('z').coefficients

"""Nearest-neighbour spin-½ Heisenberg antiferromagnets on three cubic lattices."""

# Primitive vectors, then the thermal order. Two field derivatives give χ through N−1.
lattices = {
    "SC":  ([[1,0,0], [0,1,0], [0,0,1]], 11),
    "BCC": ([[-1,1,1], [1,-1,1], [1,1,-1]], 10),
    "FCC": ([[0,1,1], [1,0,1], [1,1,0]], 9),
}
data = {}
for name, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0,0,0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    # Allow the cubic high-order grids to pass the default 100,000 clusters.
    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational",
                                limits=dict(max_clusters=5_000_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=6)
    data[name] = dict(C=r.heat_capacity().coefficients, log_z=r.log_partition().coefficients,
                      chi=r.susceptibility("z").coefficients)

outputs["cubic"] = data

"""Heat capacity and uniform susceptibility of the honeycomb antiferromagnet."""
from math import sqrt

h = sqrt(3)/2
cell = glc.unit_cell([h, 1.5], [-h, 1.5], [0, 0, 1], dimension=2, coordinates="fractional")
cell.add_site([0, 0])
cell.add_site([1/3, 1/3])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The high-order expansion needs more than the default 100,000 clusters.
limits = dict(max_clusters=6_000_000)
# A field-free run reaches one additional thermodynamic coefficient.
zero = glc.high_temperature(model, order=16, symmetry=True, limits=limits)
heat = zero.run(threads=4).heat_capacity().coefficients

calc = glc.high_temperature(model, order=15, symmetry=True, limits=limits)
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=4)
data = dict(C=heat, chi=r.susceptibility("z").coefficients)

outputs["honeycomb"] = data

"""Kagome Heisenberg antiferromagnet, Table 1. Heat and susceptibility in βJ."""
from math import sqrt


cell = glc.unit_cell([1, 0], [0.5, sqrt(3)/2], coordinates="fractional")
for p in ([0, 0], [0.5, 0], [0, 0.5]):
    cell.add_site(p)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The kagome order-14 response needs more than the default 100,000 clusters.
calc = glc.high_temperature(model, order=14, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=12_000_000))
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=6)
data = dict(C=r.heat_capacity().coefficients,
            chi=r.susceptibility("z").coefficients)

outputs["kagome"] = data

"""Spin-½ antiferromagnets in the plane. Pure axes of the square grid and isotropic triangle."""
from math import sqrt


data = {}
# The diagonal-only square splits into two square sublattices. Measure it directly.
for name, row, shell, order in [("Square", [0, 1], 1, 13),
                                 ("Diagonal", [0, 1], 2, 13),
                                 ("Triangle", [0.5, sqrt(3)/2], 1, 11)]:
    cell = glc.unit_cell([1, 0], row)
    cell.add_site([0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell, shell=shell), 1)
    # These orders exceed the default 100,000 clusters on the two planar lattices.
    calc = glc.high_temperature(model, order=order, arithmetic="rational", symmetry=True,
                                limits=dict(max_clusters=7_000_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=6)
    data[name] = dict(C=r.heat_capacity().coefficients,
                      chi=r.susceptibility("z").coefficients)

outputs["planes"] = data

"""Spin-½ nearest-neighbour pyrochlore antiferromagnet. Per-spin series in βJ."""

cell = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0], coordinates="fractional")
for site in ([0,0,0], [.5,0,0], [0,.5,0], [0,0,.5]):
    cell.add_site(site)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# The four-site pyrochlore cell exceeds the default 100,000 clusters at these orders.
calc = glc.high_temperature(model, order=11, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=4_000_000))
calc.add_observable("z", glc.spin("z"))  # Uniform χ through β¹⁰.
r = calc.run(threads=6)
data = dict(C=r.heat_capacity().coefficients, log_z=r.log_partition().coefficients,
            chi=r.susceptibility("z").coefficients)

outputs["pyrochlore"] = data

"""Square J₁–J₂ heat capacity and uniform susceptibility."""

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
# Ten directions fix a degree-nine polynomial. The eleventh checks it.
grid = [(1, 0), (0, 1), (1, 3), (1, -3), (3, 2), (3, -2),
        (3, -1), (1, 4), (1, -4), (4, 1), (4, -1)]
data = {}
for a, b in grid:
    model = glc.model(cell, spin=0.5)
    if a:
        model.add_exchange(glc.neighbours(cell), a)  # Axial J₁.
    if b:
        model.add_exchange(glc.neighbours(cell, shell=2), b)  # Diagonal J₂.
    # Mixed bonds exceed the default 100,000 clusters. Two field insertions leave degree seven for Tχ.
    calc = glc.high_temperature(model, order=9, arithmetic="rational", symmetry=True,
                                limits=dict(max_clusters=12_000_000))
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=4)
    data[f"{a},{b}"] = dict(C=r.heat_capacity().coefficients,
                            chi=r.susceptibility("z").coefficients)

outputs["square"] = data

"""Square Heisenberg antiferromagnet, including the square limits of two-coupling series."""

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# The order-14 square lattice exceeds the default 100,000 clusters.
calc = glc.high_temperature(model, order=14, symmetry=True, limits=dict(max_clusters=14_000_000))
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=4)
outputs["square14"] = dict(C=r.heat_capacity().coefficients, chi=r.susceptibility('z').coefficients)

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
