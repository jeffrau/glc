"""Transverse-field Ising chain at high temperature.

See examples/native/tfim_chain_high_temperature.json.
"""
import glc

config = glc.load_example("tfim_chain_high_temperature")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=6)
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition(),
               result.expectation("Sx"), result.susceptibility("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
