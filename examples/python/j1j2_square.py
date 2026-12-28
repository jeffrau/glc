"""Frustrated square-lattice J1-J2 antiferromagnet, J1=1 J2=1/2.

See examples/native/j1j2_square.json.
"""
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
m = glc.model(cell, spin=0.5, name="Frustrated square-lattice J1-J2 antiferromagnet, J1=1 J2=1/2")
m.add_exchange(glc.neighbours(cell), 1)
m.add_exchange(glc.neighbours(cell, shell=2), 0.5)

calc = glc.high_temperature(m, order=4, symmetry=True, limits={"max_clusters": 300000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run()
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("Sz"), result.susceptibility("Sz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
