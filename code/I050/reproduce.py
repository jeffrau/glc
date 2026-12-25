"""Oitmaa, Phys. Rev. B 108, 014414 (2023), Tables II and V.

Spin-1/2 antiferromagnet on the fcc lattice, each bond counted once, Eq. (1),
    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ik>> S_i·S_k,
with first and second neighbours. Ground-state energy per spin about four collinear states, in
powers of λ, which multiplies the transverse exchange. A term with an adjustable parameter t
is moved between the two parts and cancels at λ = 1,
    H0 → H0 - t Σ_i σ_i Sᶻ_i,   V → V + t Σ_i σ_i Sᶻ_i,
where σ_i = ±1 is the direction of spin i in the ordered state.

The paper goes to λ¹⁰ in Table II and to λ⁸ in Table V. Here it is λ⁸ and λ⁶.
"""
import json
import glc

# Four sites of the cubic cell, its edge being 1.
basis = [[0, 0, 0], [0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]]

# For each state in Fig. 1: the magnetic cell, σ on the four sites, a translation that reverses
# every spin, J2/J1, the values of t and the order.
cube = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
double = [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]  # second neighbours are opposite
states = {
    "AF1": (cube, [1, 1, -1, -1], None, 0, [0, 0.5], 8),
    "AF3": (double, [1, 1, -1, -1], [0, 0, 1], 0, [0, 0.5], 8),
    "planes": (fcc, [1, -1, -1, -1], [1, 0, 0], 0.7, [0, 1], 6),  # AF2a, parallel (111) planes
    "tetra": (fcc, [1, 1, 1, 1], [1, 0, 0], 0.7, [0, 1], 6),      # AF2b
}

data = {}
for name, (vectors, signs, translation, J2, t_values, order) in states.items():
    cell = glc.unit_cell(*vectors)
    sites = basis
    if translation:
        sites = basis + [[x + d for x, d in zip(site, translation)] for site in basis]
        signs = signs + [-s for s in signs]
    for site in sites:
        cell.add_site(site)

    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    if J2:
        model.add_exchange(glc.neighbours(cell, 2), J2)

    for t in t_values:
        # The default limit of 100,000 clusters is too small at order eight.
        calc = glc.ising(model, axes=[[0, 0, s] for s in signs], order=order, algorithm="sites",
                         symmetry=True, auxiliary_field=t, limits={"max_clusters": 12_000_000})
        data[f"{name},{t}"] = calc.run(threads=8).energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
