import json, glc
outputs = {}
"""Spin-one Kitaev honeycomb, positive single-ion anisotropy D = 1."""
from math import sqrt

sx, sy, sz = glc.spin_components()
cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2,
                     coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

# For spin one, (n·S)² projects onto the two excited states. Use the Sz basis.
# Keep the original rounding of the complex [111] matrix.
v = (1-1j)/sqrt(2)
q111 = [[2/3, v/3, -1j/3], [v.conjugate()/3, 2/3, -v/3], [1j/3, -v.conjugate()/3, 2/3]]
q100 = sz**2  # Eq. (2) calls the z axis D100.

data = {}
for label, q, order in [("111", q111, 8), ("100", q100, 8)]:
    model = glc.model(cell, spin=1)
    for site in (a, b):
        model.set_onsite(site, q)
    # Each nearest-neighbour direction couples a different spin component.
    for axis, shift in enumerate(([0, 0], [-1, 0], [0, -1])):
        exchange = [[0]*3 for _ in range(3)]
        exchange[axis][axis] = 1
        model.add_exchange(a, b, shift, exchange)
    calc = glc.high_field(model, order=order)
    calc.add_observable("occupation", glc.onsite([q, q]))
    result = calc.run(threads=3)
    data[label] = result.to_dict()

outputs["base"] = data

"""Spin-one Kitaev honeycomb, positive single-ion anisotropy D = 1."""
from math import sqrt

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2,
                     coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

# For spin one, (n·S)² projects onto the two excited states. Use the Sz basis.
q100 = [[1, 0, 0], [0, 0, 0], [0, 0, 1]]  # Eq. (2) calls the z axis D100.

model = glc.model(cell, spin=1)
for site in (a, b):
    model.set_onsite(site, q100)
# Each nearest-neighbour direction couples a different spin component.
for axis, shift in enumerate(([0, 0], [-1, 0], [0, -1])):
    exchange = [[0]*3 for _ in range(3)]
    exchange[axis][axis] = 1
    model.add_exchange(a, b, shift, exchange)
# Measure the projector directly through ten. The energy alone is cheaper at higher orders.
calc = glc.local_product(model, order=10, symmetry=True)
calc.add_observable("occupation", glc.onsite([q100, q100]))
direct = calc.run(threads=12)

# At order 16 support enumeration exceeds 100,000 before the bridge filter.
calc = glc.local_product(model, order=16, symmetry=True, limits=dict(max_clusters=5_000_000))
result = calc.run(threads=8)
data = {"direct": direct.to_dict(), "100": result.to_dict()}

outputs["axial"] = data

"""Spin-one Kitaev honeycomb, positive single-ion anisotropy D = 1."""
from math import sqrt

cell = glc.unit_cell([1, 0, 0], [0.5, sqrt(3)/2, 0], [0, 0, 2], dimension=2,
                     coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

# For spin one, (n·S)² projects onto the two excited states. Use the Sz basis.
v = (1-1j)/sqrt(2)
q111 = [[2/3, v/3, -1j/3], [v.conjugate()/3, 2/3, -v/3], [1j/3, -v.conjugate()/3, 2/3]]

model = glc.model(cell, spin=1)
for site in (a, b):
    model.set_onsite(site, q111)
# Each nearest-neighbour direction couples a different spin component.
for axis, shift in enumerate(([0, 0], [-1, 0], [0, -1])):
    exchange = [[0]*3 for _ in range(3)]
    exchange[axis][axis] = 1
    model.add_exchange(a, b, shift, exchange)
calc = glc.local_product(model, order=10, symmetry=True)
result = calc.run(threads=14)
data = {"111": result.to_dict()}

outputs["trigonal"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
