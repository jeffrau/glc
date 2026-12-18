"""Anisotropic rare-earth pyrochlore, Oitmaa et al. 2013 parameters (kelvin).
Quick interface example: order 4; use --order to request a longer series.
Full Hamiltonian and parameters: packaged examples/pyrochlore_anisotropic.json.
"""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=4)
parser.add_argument("--save", help="write the complete result as JSON")
args = parser.parse_args()
config = glc.load_example("pyrochlore_anisotropic")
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
