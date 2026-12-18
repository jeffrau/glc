"""Evaluate a saved C++/Python result along a new momentum path, without rerunning."""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("result", nargs="?", help="CLI or Python result JSON")
args = parser.parse_args()
if args.result:
    result = glc.Result.load(args.result)
else:
    result = glc.run(glc.load_example("tfim_chain_dynamics"), order=6)
print(result.describe())
path = [[i / 20, 0, 0] for i in range(11)]
for point in result.spectrum(path, at=0.2):
    print(point["q"], point["energies"])
    for probe in point.get("probes", []):
        print(probe["name"], probe["band_weights"])
