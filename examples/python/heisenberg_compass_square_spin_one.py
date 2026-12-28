"""Spin-one square Heisenberg-compass FM at theta/pi=0.25, moment +x.

See examples/native/heisenberg_compass_square_spin_one.json.
"""
import glc

config = glc.load_example("heisenberg_compass_square_spin_one")
result = glc.run(config, order=4)
print(result)

series = result.energy
print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
