"""Square bilayer, interlayer exchange 1 and variable in-plane exchange."""
import json

import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2], dimension=2, coordinates="fractional")
a, b = cell.add_site([0, 0, -0.25]), cell.add_site([0, 0, 0.25])
data = {}
order = 11
# Resolve the polynomial in the plane coupling at every thermal order.
for plane in range(order + 1):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    for site in (a, b):
        for shift in ([1, 0], [0, 1]):
            model.add_exchange(site, site, shift, plane)
    # The square bilayer exceeds the default 100,000 cluster orbits at order eleven.
    calc = glc.high_temperature(model, order=order, arithmetic="rational", symmetry=True,
                                limits=dict(max_clusters=1_500_000))
    calc.add_observable("magnetization", glc.spin("z"))
    data[plane] = calc.run(threads=6).to_dict()  # Share the thermal traces across workers.

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
