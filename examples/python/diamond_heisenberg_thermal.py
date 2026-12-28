"""Spin-half diamond Heisenberg antiferromagnet.

See examples/native/diamond_heisenberg_thermal.json.
"""
import glc

config = glc.load_example("diamond_heisenberg_thermal")
config["observable"]["name"] = "staggered"
result = glc.run(config, order=4)
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("staggered"), result.susceptibility("staggered")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
