"""Square-lattice Ising model in a transverse field.

See examples/native/tfim_square.json.
"""
import glc

config = glc.load_example("tfim_square")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
