"""TFIM chain with local spin dynamical probes.

See examples/native/tfim_chain_dynamics.json.
"""
import glc

config = glc.load_example("tfim_chain_dynamics")
result = glc.run(config, order=4)
result.save("dynamics.json")
print(result)

# The packaged input has one unnamed transverse spin observable.
for series in (result.energy, result.series("observable_per_site")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

points = config["expansion"]["momenta"]
for point in result.spectrum(points, at=0.2):
    print("q =", point["q"], "energies(lambda=0.2) =", point["energies"])
    for probe in point["probes"]:
        print(probe["name"], "one-particle band weights =", probe["band_weights"])
