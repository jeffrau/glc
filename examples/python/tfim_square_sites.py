"""Square-lattice Ising model expanded about the field axis.
Exact high-field mapping: +x reference and SzSz bonds give zero bond diagonal.
The site backend therefore has the same H0 and V as the high-field expansion.

See examples/native/tfim_square_sites.json.
"""
import glc

config = glc.load_example("tfim_square_sites")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
