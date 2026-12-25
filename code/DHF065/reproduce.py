"""Bradley and Singh, arXiv:2108.05040v1 (Phys. Rev. B 105, L060405). Spin-1 Kitaev model.

On the honeycomb lattice, Eqs. (1) to (3),
    H = K [Σ_x Sˣ_i Sˣ_j + Σ_y Sʸ_i Sʸ_j + Σ_z Sᶻ_i Sᶻ_j] + anisotropy,
where the sums run over the three directions of bonds and the anisotropy is one of
    D111  (D/3) Σ_i (Sˣ_i + Sʸ_i + Sᶻ_i)²
    D100  D Σ_i (Sᶻ_i)²
Ground-state energy in powers of K/D for D > 0, about the product of the states that the
anisotropy leaves at zero energy. The other two states of a spin have energy D. Here D = 1.
The order is 10 for D111, as in the paper, and 16 for D100, where the paper goes on to 24.
"""
import json
import glc

Sx, Sy, Sz = glc.spin_components()
cell = glc.unit_cell([1, 0], [1/2, 3**0.5/2], coordinates="fractional")
a, b = cell.add_site([0, 0]), cell.add_site([1/3, 1/3])

data = {}
for name, anisotropy, order in [("D111", (Sx + Sy + Sz)**2/3, 10), ("D100", Sz**2, 16)]:
    model = glc.model(cell, spin=1)
    for site in (a, b):
        model.set_onsite(site, anisotropy)
    model.add_exchange(a, b, [0, 0], [[1, 0, 0], [0, 0, 0], [0, 0, 0]])   # x bonds
    model.add_exchange(a, b, [-1, 0], [[0, 0, 0], [0, 1, 0], [0, 0, 0]])  # y bonds
    model.add_exchange(a, b, [0, -1], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])  # z bonds
    # The D100 series at order 16 exceeds the default limit of 100,000 clusters.
    calc = glc.local_product(model, order=order, symmetry=True,
                             limits={"max_clusters": 5_000_000})
    data[name] = calc.run(threads=8).energy.coefficients  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
