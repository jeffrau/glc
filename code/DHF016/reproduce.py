"""Hamer, Zheng and Singh, Phys. Rev. B 68, 214408 (2003). Alternating spin-1/2 chain,

    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i-1}·S_{2i}], Eq. (30),
expanded in λ about isolated dimers. Integrated structure factor S(k) and the parts of it
from one triplet, S_1p(k), and from two triplets, S_2p(k), including two bound states.
The distance between dimers is d = 1 and the two spins of a dimer are d/2 apart.
"""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
Sz = {"Sz": glc.spin("z")}

# Momenta q = kd/2π. The first 60 are midpoints for averages over 0 < kd/2 < π, enough for
# the harmonics cos(n kd/2) with n ≤ 27 that occur through λ¹³. Then kd = π and 2π.
momenta = [[(j + 0.5)/60] for j in range(60)] + [[0.5], [1]]

# The largest chains need more than the default workspace.
calc = glc.local_product(model, blocks=[[a, b]], order=13, wave_storage="sparse",
                         limits={"max_local_workspace_bytes": 18 * 1024**3})
calc.add_excitations(momenta=momenta)
calc.add_dynamical_structure_factor(Sz)
calc.add_static_structure_factor(Sz, momenta=momenta)
result = calc.run()
data = {"momenta": momenta,
        "S": [result.variance("Sz", momentum=q).coefficients for q in momenta],
        "S1": [result.one_particle_weight("Sz", momentum=q).coefficients for q in momenta]}

# Amplitudes for creating two triplets, through λ¹². They start at order λ, so the
# weights follow through λ¹³. The largest chain needs about 33 GB.
calc = glc.local_product(model, blocks=[[a, b]], order=12, wave_storage="sparse",
                         limits={"max_local_workspace_bytes": 48 * 1024**3})
calc.add_two_particle()
calc.add_dynamical_structure_factor(Sz)
pair = calc.run()
data["S2"] = [point.total_weight("Sz").coefficients for point in pair.pair_weight_series(momenta)]

# The two triplet bound states at kd = π. A single hop changes the separation of the two
# triplets by one dimer, and its amplitude vanishes at this momentum. Odd and even
# separations then decouple. T1 has odd ones and T2 even ones.
for name, parity in [("T1", "odd"), ("T2", "even")]:
    point, = pair.pair_bound_series([[0.5]], relative_parity=parity)
    triplet, = [state for state in point.bound_states if state.multiplicity == 3]
    data[name] = triplet.weight("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
