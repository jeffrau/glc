"""Zheng, Hamer and Singh, Phys. Rev. Lett. 91, 037206 (2003), Figs. 1–2.
Alternating spin-1/2 chain with dimer spacing d = 1 and λ = 0.27,
    H = Σ_i [S_{2i}·S_{2i+1} + λ S_{2i-1}·S_{2i}].
Expand about λ = 0. The journal weights go to order 13 and the preprint to 11.
The numerical two-triplet calculation follows Phys. Rev. B 68, 214408, Sec. III.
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

# The two-triplet Hamiltonian and creation amplitudes run through power 12.
# Use a larger starting mesh near a threshold. Two coarse meshes can miss the same pole.
grid = {
    0.27: [i/160 for i in range(1, 321)],
}
data["levels"] = []
for lam, points in grid.items():
    for x in points:
        fine = (106 <= x*160 <= 112 or 144 <= x*160 <= 146
                or 174 <= x*160 <= 176 or 208 <= x*160 <= 214)
        p, = pair.pair_spectrum([[x/2]], at=lam, order=12, solver="green",
                                mesh=4096 if fine else 32, max_mesh=16384 if fine else 4096,
                                tolerance=1e-11 if fine else 1e-10)
        if not p["mesh_converged"]:
            raise ArithmeticError(f"Unresolved two-triplet spectrum at λ = {lam}, kd/π = {x}")
        poles = sorted((b.energy, b.weight("Sz")) for b in p.bound_states if b.multiplicity == 3)
        data["levels"].append([lam, x, p.total_weight("Sz"), [w for e, w in poles]])

with open("result.json", "w") as file:
    json.dump(data, file)
