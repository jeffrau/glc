"""Transverse-field Ising chain in the high-field phase.

See examples/native/tfim_chain.json.
"""
import glc

config = glc.load_example("tfim_chain")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=6)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
