"""Evaluate a saved C++/Python result along a new momentum path, without rerunning."""
import glc

# Run tfim_chain_dynamics.py first.
result = glc.Result.load("dynamics.json")
print(result.describe())
path = [[i / 20, 0, 0] for i in range(11)]
for point in result.spectrum(path, at=0.2):
    print(point["q"], point["energies"])
    for probe in point.get("probes", []):
        print(probe["name"], probe["band_weights"])
