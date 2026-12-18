"""Spin-half diamond J1-J2 Neel antiferromagnet, J2/J1=0.
Quick interface example: order 4; use --order to request a longer series.
Full Hamiltonian and parameters: packaged examples/diamond_heisenberg_neel.json.
"""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=4)
parser.add_argument("--save", help="write the complete result as JSON")
args = parser.parse_args()
config = glc.load_example("diamond_heisenberg_neel")
result = glc.run(config, order=args.order)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
print("e(lambda=0.2) =", result.series("energy_per_site")(0.2))
if args.save:
    result.save(args.save)
