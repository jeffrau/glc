# Er2Ti2O7, Eq. (1). Per-spin series in beta = 1/T with energies in kelvin.
import json
from math import sqrt
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]):
    cell.add_site(position)

# Eight workers share the cluster sums. The response needs 366,552 symmetry orbits, above the default 100,000.
limits = {"max_clusters": 500_000}
data = {}
Jpm, Jpp = .754, .487
for name, Jzz, Jzp in [("two", 0, 0), ("four", -.290, -.102)]:
    model = glc.model(cell, spin=.5)
    for bond in glc.neighbours(cell):
        # Opposite edges share gamma = a + i b. The phase zeta is -conj(gamma).
        a, b = {1: (1, 0), 2: (-.5, sqrt(3)/2), 3: (-.5, -sqrt(3)/2)}[bond.a.index ^ bond.b.index]
        model.add_exchange(bond, [[-2*Jpm + 2*Jpp*a, -2*Jpp*b, -2*Jzp*a],
                                  [-2*Jpp*b, -2*Jpm - 2*Jpp*a, -2*Jzp*b],
                                  [-2*Jzp*a, -2*Jzp*b, Jzz]])
    sym = {"enabled": True, "action": "spin_space"}  # Reduce the order-11 cluster inventory.
    result = glc.high_temperature(model, order=11, symmetry=sym, limits=limits).run(threads=8)
    data[name] = {"lnZ": result.log_partition().coefficients}

# Tables III and IV use all four exchanges. Two field insertions cost two powers in chi/beta.
response = glc.high_temperature(model, order=9, symmetry=True, limits=limits)
equal = glc.high_temperature(model, order=6, symmetry=True, limits=limits)
for axis in "xy":
    response.add_expectation(axis, glc.spin(axis))
    response.add_susceptibility(axis)
equal.add_static_structure_factor({axis: glc.spin(axis) for axis in "xy"})
chi, moments = response.run(threads=8), equal.run(threads=8)
for axis in "xy":
    data["chi" + axis*2 + "_over_beta"] = chi.susceptibility(axis).coefficients[1:]
    data["C2_" + axis] = moments.variance(axis).coefficients

# Eq. (4) projects the [111] moment onto each local frame in basis order.
x, y, z = glc.spin_components()
u, v, gzz = sqrt(2)*6.05/3, sqrt(2/3)*6.05, 2.5
uniform = glc.high_temperature(model, order=8, symmetry=True, limits=limits)
uniform.add_observable("M111", glc.onsite([gzz*z, -2*u*x - gzz/3*z, u*x - v*y - gzz/3*z, u*x + v*y - gzz/3*z]))
data["chi111_over_beta"] = uniform.run(threads=8).susceptibility("M111").coefficients[1:]

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
