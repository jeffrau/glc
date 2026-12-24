"""Spin-1/2 Heisenberg chain, exchange -2 in units of J.
Even frequency moments of the Pauli z correlation and thermal spin and torque terms.
"""
import json

import glc

chain = glc.model()
site = chain.add_spin(0.5)
chain.add_exchange(site, site, [1], -2)
moments = glc.frequency_moments(chain, order=30)
moments.add_observable("z", glc.spin([0, 0, 2]))
result = moments.run()
data = {"moments": [result.frequency_correlation("z", delta=[j]).real[::2]
                          for j in range(16)]}

# A seven-site ring supplies the thermal coefficients at separations 0, 1 and 2.
ring = glc.model()
sites = [ring.add_spin(0.5) for i in range(7)]
bonds = [ring.cell.bond(sites[i-1], sites[i], [0]) for i in range(7)]
ring.add_exchange(bonds, [[-2, 0, 0], [0, -2, 0], [0, 0, -2]])
torque = [[0, 4, 0], [-4, 0, 0], [0, 0, 0]]
calc = glc.high_temperature(ring, order=4)
for i in range(3):
    calc.add_observable(f"s{i}", glc.spin([0, 0, 2], site=sites[i]))
    probe = glc.bond_operator(bonds[i:i+2], tensors=[list(zip(*torque)), torque])
    calc.add_observable(f"t{i}", probe)
calc.add_covariances()
result = calc.run()
rows = {}
for op in ("s", "t"):
    for j in range(3):
        a, b = op + "0", op + str(j)
        rows[b] = [result.covariance(a, b, per="cell").real.coefficients[2],
                   result.susceptibility(a, b, per="cell").coefficients[3]]
data["ring"] = {"1,1,1": rows}

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
