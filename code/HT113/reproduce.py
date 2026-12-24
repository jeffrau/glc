"""Eqs. (2.5)–(2.10). Longitudinal Pauli moments of the infinite XYZ chain."""
import glc
import json
from itertools import product

# At Jx=1, eleven nodes resolve degrees 0–10 in Jy and Jz.
points = list(product(range(-5, 6), repeat=2)) + [(6, -3)]  # independent test
data = {}
for y, z in points:
    m = glc.model()
    site = m.add_spin(0.5)
    m.add_exchange(site, site, [1], [[-2,0,0], [0,-2*y,0], [0,0,-2*z]])
    calc = glc.frequency_moments(m, order=10)
    calc.add_observable("z", glc.spin([0,0,2]))  # σᶻ = 2 Sᶻ
    r = calc.run(threads=1)
    data[f"{y},{z}"] = [r.frequency_correlation("z", delta=[n]).real for n in range(6)]

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
