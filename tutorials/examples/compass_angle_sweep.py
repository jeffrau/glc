"""Spin-one FM Heisenberg-compass: J=-cos(theta), K=-sin(theta), moment along x.

The production benchmark uses 20 angles and order ten.
"""
import math
import glc

points = 3
for index in range(points):
    theta = math.pi * (0.01 + 0.48 * index / (points - 1))
    J, K = -math.cos(theta), -math.sin(theta)
    config = glc.load_example("heisenberg_compass_square_spin_one")
    for axis, bond in enumerate(config["model"]["bonds"]):
        bond["J"] = [[J if i == j else 0 for j in range(3)] for i in range(3)]
        bond["J"][axis][axis] += K
    result = glc.run(config, order=4, threads=2)
    gap = result.band_series([0, 0, 0])
    print("theta/pi", theta / math.pi, "lambda order", gap.order, "coefficients", gap.coefficients)
