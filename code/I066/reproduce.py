"""Sizanov and Syromyatnikov, Phys. Rev. B 84, 054445 (2011), arXiv:1105.1077.

Integer spins with a large easy-plane anisotropy D, Eq. (1),
    H = (1/2) Σ_ij J_ij S_i·S_j + D Σ_i (Sᶻ_i)².
Ground-state energy per spin and energy of one excitation with Sᶻ = ±1, through (J/D)³, about
the state with Sᶻ_i = 0 on every site. J_ij = J on nearest neighbours only. D = 1.
"""
import json
import glc

# Fig. 4 follows (0,0) - (0,π) - (π,π) - (0,0), here t = 0, 1, 2, 3. GLC counts in 2π.
def on_path(t):
    if t <= 1:
        return [0, t/2]
    if t <= 2:
        return [(t - 1)/2, 1/2]
    return [(3 - t)/2, (3 - t)/2]

path = [(2*i + 1)/10 for i in range(15)] + [2]
chain = [[i/7] for i in range(7)]  # fixes cos(np) for n ≤ 3

systems = {
    "chain S=1": (1, [[1]], chain),
    "chain S=2": (2, [[1]], chain),
    "triangular S=1": (1, [[1, 0], [1/2, 0.75**0.5]], None),
    "square S=1": (1, [[1, 0], [0, 1]], [on_path(t) for t in path]),
}
data = {"path": path, "chain": chain}
for name, (S, vectors, momenta) in systems.items():
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), 1)
    model.set_onsite(site, [[m*m if m == n else 0 for n in range(S, -S-1, -1)]
                            for m in range(S, -S-1, -1)])

    calc = glc.local_product(model, blocks=[[site]], order=3)
    if momenta:
        calc.add_excitations()
    result = calc.run()
    data[name] = {"ground": result.energy.coefficients}
    if momenta:
        # Sᶻ = 1 and Sᶻ = -1 have the same energy.
        data[name]["excited"] = [branch["energy"] for band in result.band_branches(momenta)
                                 for branch in band["branches"] if branch["multiplicity"] == 2]

with open("result.json", "w") as f:
    json.dump(data, f)
