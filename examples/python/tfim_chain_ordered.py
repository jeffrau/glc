"""Transverse-field Ising chain in the ordered phase.

See examples/native/tfim_chain_ordered.json.
"""
import glc

config = glc.load_example("tfim_chain_ordered")
config["observable"]["name"] = "Sz"
result = glc.run(config, order=6)
print(result)

for series in (result.energy, result.expectation("Sz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

print("e(lambda=0.2) =", result.energy(0.2))
