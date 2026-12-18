"""Frustrated square-lattice J1-J2 antiferromagnet, J1=1 J2=1/2.
Quick interface example: order 4; use --order to request a longer series.
Full Hamiltonian and parameters: packaged examples/j1j2_square.json.
"""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=4)
parser.add_argument("--save", help="write the complete result as JSON")
args = parser.parse_args()
config = glc.load_example("j1j2_square")
result = glc.run(config, order=args.order)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", result.heat_capacity()(beta))
if args.save:
    result.save(args.save)
