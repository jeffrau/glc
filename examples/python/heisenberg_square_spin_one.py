"""Spin-one square-lattice Heisenberg antiferromagnet.

See examples/native/heisenberg_square_spin_one.json.
"""
import glc

config = glc.load_example("heisenberg_square_spin_one")
config["observable"]["name"] = "Sz"
result = glc.run(config, order=4)
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("Sz"), result.susceptibility("Sz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
