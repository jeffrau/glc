"""Spin-half diamond J1-J2 Néel antiferromagnet, J2/J1=0.

See examples/native/diamond_heisenberg_neel.json.
"""
import glc

config = glc.load_example("diamond_heisenberg_neel")
config["observable"]["name"] = "staggered"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("staggered")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

print("e(lambda=0.2) =", result.energy(0.2))
