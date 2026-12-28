"""Square Heisenberg-compass FM: J=-1 K=-1, moment +x.

See examples/native/heisenberg_compass_square_ground.json.
"""
import glc

config = glc.load_example("heisenberg_compass_square_ground")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

print("e(lambda=0.2) =", result.energy(0.2))
