"""Spin-half Kitaev honeycomb in normalized [111] field b=1.

See examples/native/kitaev_111_ground.json.
"""
import glc

config = glc.load_example("kitaev_111_ground")
config["observable"]["name"] = "S111"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("S111")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

print("e(lambda=0.2) =", result.energy(0.2))
