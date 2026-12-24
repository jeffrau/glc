"""Journal Fig. 3. Frustrated square lattice, with exchanges in kelvin."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), "61/100")
model.add_exchange(glc.neighbours(cell, shell=2), "61/10")
# The tenth log-partition series gives U and χ through β⁹ and uses 219,814 graphs.
calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs",
                            arithmetic="rational", limits={"max_clusters": 300_000})
calc.add_observable("z", glc.spin("z"))
series = calc.run(threads=2).to_dict()["series"]
data = {key: series[key + "_per_site"]["coefficients"] for key in ("energy", "susceptibility")}
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
