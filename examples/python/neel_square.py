"""Square Néel antiferromagnet, two-site magnetic cell.

See examples/native/neel_square.json.
"""
import glc

config = glc.load_example("neel_square")
config["observable"]["name"] = "staggered"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("staggered")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
