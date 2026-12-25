"""Oitmaa and Plischke, J. Phys. C 9, 2093 (1976), Eqs. (11) to (13).

Spin-1/2 Ising model in a transverse field on the simple, body-centred and face-centred cubic
lattices, Eq. (1),
    H = -J Σ_<ij> Sᶻ_i Sᶻ_j - Γ Σ_i Sˣ_i.
High-temperature series for the fluctuation of the order parameter, Eq. (5),
    Y = (4/N) <(Σ_i Sᶻ_i)²>,
in powers of K = βJ/4 and h = βΓ/2.

GLC expands in β. With J = 4 and Γ = 2η this is an expansion in K at fixed η = h/K, as in
Eq. (16). Several values of η separate the powers of h in compare.py.
"""
import json
import glc

vectors = {"sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
           "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
           "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0]),
           "chain": ([1],)}

# Lattice, highest power of β, values of η. The paper goes to order 10 on every lattice.
# The chain gives the terms with one or two factors K for the other three, see compare.py.
runs = [("sc", 10, [0]), ("sc", 8, [1, 2, 3, 4]),
        ("bcc", 10, [0]), ("bcc", 7, [1, 2, 3, 4]),
        ("fcc", 8, [0]), ("fcc", 6, [1, 2, 3]),
        ("chain", 10, [0, 1, 2, 3, 4, 5])]

data = {lattice: {} for lattice in vectors}
for lattice, order, ratios in runs:
    cell = glc.unit_cell(*vectors[lattice])
    cell.add_site([0]*len(vectors[lattice]))
    for eta in ratios:
        model = glc.model(cell, spin=0.5, field=[2*eta, 0, 0])
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"2Sz": glc.spin([0, 0, 2])})
        data[lattice][eta] = calc.run(threads=8).variance("2Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
