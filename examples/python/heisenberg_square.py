"""Square-lattice spin-half Heisenberg antiferromagnet.

See examples/native/heisenberg_square.json.
"""
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
m = glc.model(cell, spin=0.5)
m.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(m, order=4, symmetry=glc.has_spglib)
calc.add_observable("mz", glc.spin("z"))
result = calc.run()
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("mz"), result.susceptibility("mz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
