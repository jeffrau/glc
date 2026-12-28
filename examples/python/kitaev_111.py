"""Spin-half Kitaev honeycomb in normalized [111] field b=1.

See examples/native/kitaev_111.json.
"""
import glc

config = glc.load_example("kitaev_111")
config["observable"]["name"] = "S111"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("S111")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
