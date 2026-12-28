"""Square Heisenberg-compass FM: J=-1 K=-1, moment +x.

See examples/native/heisenberg_compass_square.json.
"""
import glc

config = glc.load_example("heisenberg_compass_square")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
