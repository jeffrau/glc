"""Hamer, Zheng and Singh, Phys. Rev. B 68, 214408 (2003). Alternating spin-1/2 chain,

    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i-1}·S_{2i}], Eq. (30),
expanded in λ about isolated dimers through order 13 for Tables I–III and Figs. 8, 9 and 11. Integrated structure factor S(k) and the parts of it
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
probe = {"Sz": glc.spin("z")}

# Momenta q = kd/2π. The first 60 are midpoints for averages over 0 < kd/2 < π, enough for
# the harmonics cos(n kd/2) with n ≤ 27 that occur through λ¹³. Then kd = π and 2π.
momenta = [[(j + 0.5)/60] for j in range(60)] + [[0.5], [1]]

# The largest chains need more than the default workspace.
calc = glc.local_product(model, blocks=[[a, b]], order=13, wave_storage="sparse",
                         limits={"max_local_workspace_bytes": 18 * 1024**3})
calc.add_excitations(momenta=momenta)
calc.add_dynamical_structure_factor(probe)
calc.add_static_structure_factor(probe, momenta=momenta)
result = calc.run()
data = {"momenta": momenta,
        "S": [result.variance("Sz", momentum=q).coefficients for q in momenta],
        "S1": [result.one_particle_weight("Sz", momentum=q).coefficients for q in momenta]}

# Amplitudes for creating two triplets, through λ¹². They start at order λ, so the
# weights follow through λ¹³. The largest chain needs about 33 GB.
calc = glc.local_product(model, blocks=[[a, b]], order=12, wave_storage="sparse",
                         limits={"max_local_workspace_bytes": 48 * 1024**3})
calc.add_two_particle()
calc.add_dynamical_structure_factor(probe)
pair = calc.run()
data["S2"] = [point.total_weight("Sz").coefficients for point in pair.pair_weight_series(momenta)]

# The two triplet bound states at kd = π. A single hop changes the separation of the two
# triplets by one dimer, and its amplitude vanishes at this momentum. Odd and even
# separations then decouple. T1 has odd ones and T2 even ones.
for name, parity in [("T1", "odd"), ("T2", "even")]:
    point, = pair.pair_bound_series([[0.5]], relative_parity=parity)
    triplet, = [state for state in point.bound_states if state.multiplicity == 3]
    data[name] = triplet.weight("Sz").coefficients

# The two-triplet Hamiltonian and creation amplitudes run through power 12.
# Use a larger starting mesh near a threshold. Two coarse meshes can miss the same pole.
grid = {
    0.27: [i/160 for i in range(1, 321)],
    0.4: [i/1000 for i in sorted(list(range(50, 2001, 50)) + [860, 870, 880, 890, 920, 930, 940,
                          960, 970, 980, 990, 1010, 1020, 1030, 1040, 1060, 1070, 1080, 1085,
                          1090, 1120, 1140])],
    0.5: [i/1000 for i in sorted(list(range(50, 2001, 50)) + [820, 840, 860, 880, 920, 940, 960,
                          970, 980, 990, 1010, 1020, 1030, 1040, 1060, 1080, 1090, 1110, 1120,
                          1130, 1160, 1180, 1360])],
    0.6: [i/1000 for i in sorted(list(range(50, 2001, 50)) + [940, 960, 970, 1020, 1030, 1040,
                          1060, 1080, 1120])],
    0.7: [i/1000 for i in [700, 750, 850, 900, 940, 960, 980, 990, 1000, 1020, 1030, 1060, 1080,
                          1100, 1150, 1350, 1400]],
}
data["levels"] = []
for lam, points in grid.items():
    for x in points:
        fine = (lam == 0.27 and (106 <= x*160 <= 112 or 144 <= x*160 <= 146
                                or 174 <= x*160 <= 176 or 208 <= x*160 <= 214))
        fine |= lam == 0.7 and x in (1.12, 1.15)
        p, = pair.pair_spectrum([[x/2]], at=lam, order=12, solver="green",
                                mesh=4096 if fine else 32, max_mesh=16384 if fine else 4096,
                                tolerance=1e-11 if fine else 1e-10)
        if not p["mesh_converged"]:
            raise ArithmeticError(f"Unresolved two-triplet spectrum at λ = {lam}, kd/π = {x}")
        poles = sorted((b.energy, b.weight("Sz")) for b in p.bound_states if b.multiplicity == 3)
        data["levels"].append([lam, x, p.total_weight("Sz"), [w for e, w in poles]])

with open("result.json", "w") as file:
    json.dump(data, file)
