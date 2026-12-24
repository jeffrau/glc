"""Spin-one chain with D = 1, expanded in J/D about the m_z = 0 product."""
import json
import glc

sx, sy, sz = glc.spin_components()
cell = glc.unit_cell([1])
a = cell.add_site([0])
q = [[k/24] for k in range(13)]  # k = 2πq, including the |δ| = 1 threshold at 2π/3.
data = {}
# Both signs, the XY limit, and an isolated pair throughout the zone.
for delta in (1, -1, 0, 3):
    model = glc.model(cell, spin=1)
    model.set_onsite(a, sz**2)
    model.add_exchange(a, a, [1], [[-1,0,0], [0,-1,0], [0,0,-delta]])
    # Keep both m_z = ±1 levels on each site and pairs on different sites.
    calc = glc.local_product(model, order=4)
    calc.add_two_particle(momenta=q, evaluate_at=0.1)  # a = D/J = 10 in Fig. 4.
    spins = glc.cartesian_spins()
    calc.add_dynamical_structure_factor(spins)
    calc.add_static_structure_factor(spins, momenta=q)
    data[delta] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
