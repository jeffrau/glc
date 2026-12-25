"""Zheng, Oitmaa and Hamer, Phys. Rev. B 65, 014408 (2001). Shastry-Sutherland model.

    H = J Σ_diag S_i·S_j + J' Σ_axial S_i·S_j,  spin 1/2, Eq. (1).
J' joins nearest neighbours of a square lattice and J is on one diagonal of every second
square, so that every spin has one J bond. For small J/J' the state is Néel ordered. With
H = H0 + λV, Eqs. (4) and (5), H0 has the terms Sᶻ_i Sᶻ_j and V the terms
Sˣ_i Sˣ_j + Sʸ_i Sʸ_j of all bonds. Ground-state energy and staggered magnetization in powers
of λ about the Néel state. The paper goes to λ¹². Here the series stop at λ¹⁰.
"""
import json
import glc

# The J bond is taken as the unit of length and the J' bonds are 1/√2 long. Each cell has two
# J bonds at right angles, a-b and c-d.
cell = glc.unit_cell([2, 0], [1, 1], coordinates="cartesian")
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [1, 0], [1.5, 0.5], [1.5, -0.5])]

data = {}
for J in [1.25, 1.4]:  # J' = 1
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], J)
    model.add_exchange(c, d, [0, 0], J)
    model.add_exchange(glc.neighbours(cell), 1)

    # In the Néel state a and b are up, c and d down. The two spins on a J bond are parallel.
    neel = [1, 1, -1, -1]
    # There are 119,151 clusters that differ by symmetry. The default limit is 100,000.
    calc = glc.ising(model, axes=[[0, 0, s] for s in neel], order=10, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 1_000_000})
    calc.add_observable("M", glc.spin("z", weights=neel))
    result = calc.run(threads=8)
    data[J] = {"energy": result.energy.coefficients, "M": result.expectation("M").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
