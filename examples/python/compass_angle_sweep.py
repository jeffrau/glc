"""Spin-one FM Heisenberg-compass: J=-cos(theta), K=-sin(theta), moment along x.

Default order four keeps this interface demonstration short. The production
20-angle benchmark is order ten; use --order 10 for that order per angle.
"""
import argparse
import math
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=4)
parser.add_argument("--points", type=int, default=3)
args = parser.parse_args()
if args.points < 2:
    parser.error("--points must be at least two")
for index in range(args.points):
    theta = math.pi * (0.01 + 0.48 * index / (args.points - 1))
    J, K = -math.cos(theta), -math.sin(theta)
    config = glc.load_example("heisenberg_compass_square_spin_one")
    for axis, bond in enumerate(config["model"]["bonds"]):
        bond["J"] = [[J if i == j else 0 for j in range(3)] for i in range(3)]
        bond["J"][axis][axis] += K
    result = glc.run(config, order=args.order, threads=2)
    gap = result.band_series([0, 0, 0])
    print("theta/pi", theta / math.pi, "lambda order", gap.order, "coefficients", gap.coefficients)
