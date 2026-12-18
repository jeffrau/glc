"""Square Neel antiferromagnet, two-site magnetic cell.
Quick interface example: order 4; use --order to request a longer series.
Full Hamiltonian and parameters: packaged examples/neel_square_sites.json.
"""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, default=4)
parser.add_argument("--save", help="write the complete result as JSON")
args = parser.parse_args()
cell = glc.unit_cell([1, 1], [1, -1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
m = glc.model(cell, spin=0.5)
m.add_exchange(glc.neighbours(cell), 1)
calc = glc.ising(m, axes=[[0, 0, 1], [0, 0, -1]], order=args.order, algorithm="sites",
                 symmetry=glc.has_spglib,
                 limits=dict(max_clusters=5_500_000, kernel_cache_bytes=512 << 20))
calc.add_observable("ms", glc.spin([0, 0, 1], weights={a: 1, b: -1}))
points = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0]]
calc.add_excitations(momenta=points, evaluate_at=0.2)
result = calc.run(threads=6 if glc.has_openmp else 1)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
# These are truncated-series values at small lambda, not extrapolated gaps.
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
    for probe in point.get("probes", []):
        print(probe["name"], "one-particle band weights =", probe["band_weights"])
if args.save:
    result.save(args.save)
