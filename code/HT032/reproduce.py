"""Spin-½ nearest-neighbour pyrochlore antiferromagnet. Per-spin series in βJ."""
import json
import glc

cell = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0], coordinates="fractional")
for site in ([0,0,0], [.5,0,0], [0,.5,0], [0,0,.5]):
    cell.add_site(site)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
# The four-site pyrochlore cell exceeds the default 100,000 clusters at these orders.
calc = glc.high_temperature(model, order=11, symmetry=True, arithmetic="rational",
                            limits=dict(max_clusters=4_000_000))
calc.add_observable("z", glc.spin("z"))  # Uniform χ through β¹⁰.
r = calc.run(threads=6)
data = dict(C=r.heat_capacity().coefficients, log_z=r.log_partition().coefficients,
            chi=r.susceptibility("z").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # Keep the exact fractions.
