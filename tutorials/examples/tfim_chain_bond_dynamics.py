"""TFIM chain with spin and bond dynamical probes.

See examples/native/tfim_chain_bond_dynamics.json.
"""
import glc

config = glc.load_example("tfim_chain_bond_dynamics")
config["observable"]["name"] = "Sx"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sx")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
    for probe in point["probes"]:
        print(probe["name"], "one-particle band weights =", probe["band_weights"])
