"""Two-sublattice anisotropic chain.

See examples/native/anisotropic_chain.json.
"""
import glc

config = glc.load_example("anisotropic_chain")
config["observable"]["name"] = "Mz"
result = glc.run(config, order=3)
print(result)

for series in (result.energy, result.expectation("Mz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
