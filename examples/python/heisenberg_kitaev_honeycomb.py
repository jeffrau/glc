"""Honeycomb Heisenberg-Kitaev, J=K=1 (S operators).

See examples/native/heisenberg_kitaev_honeycomb.json.
"""
import glc

config = glc.load_example("heisenberg_kitaev_honeycomb")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("Sx"), result.susceptibility("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
