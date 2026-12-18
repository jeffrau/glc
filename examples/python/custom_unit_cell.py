"""Anisotropic mixed-spin chain in a tilted field, with local g tensors."""
import glc

cell = glc.unit_cell([1], coordinates="fractional")
a = cell.add_site([0])
b = cell.add_site([0.4])
m = glc.model(cell, spin={a: 0.5, b: 1}, field=[0.1, 0.2, 0.3])
m.set_g(a, [[2, 0.1, 0], [0.1, 2.2, 0], [0, 0, 1.8]])
m.set_g(b, [[1.9, 0, 0], [0, 2.1, 0], [0, 0, 2.3]])
m.set_onsite(b, [[0.15, 0, 0], [0, 0, 0], [0, 0, 0.15]])
m.add_exchange(a, b, [0], [[1, 0.2, 0], [-0.2, 0.8, 0.1], [0, 0.1, 1.2]])
m.add_exchange(b, a, [1], [[0.7, 0, 0.1], [0, 0.6, 0], [0.1, 0, 0.9]])

calc = glc.high_temperature(m, order=4)
calc.add_observable("mz", glc.moment([0, 0, 1]))
result = calc.run()
for name in ("energy_per_site", "observable_per_site", "susceptibility_per_site"):
    s = result.series(name)
    print(name, "beta order", s.order, "coefficients", s.coefficients, "value at beta=0.1", s(0.1))
