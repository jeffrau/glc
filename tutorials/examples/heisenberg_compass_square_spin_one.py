"""Spin-one square Heisenberg-compass FM at theta/pi=0.25, moment +x.

See examples/native/heisenberg_compass_square_spin_one.json.
"""
import glc

config = glc.load_example("heisenberg_compass_square_spin_one")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
# These are truncated-series values at small lambda, not extrapolated gaps.
points = config["expansion"].get("momenta", [[0, 0, 0]])
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
    for probe in point.get("probes", []):
        print(probe["name"], "one-particle band weights =", probe["band_weights"])
