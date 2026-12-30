"""Singh and Huse, Phys. Rev. Lett. 68, 1766 (1992), Table I.

Spin-1/2 Heisenberg antiferromagnet H = 4 Σ_<ij> S_i·S_j on the triangular and kagome
lattices, expanded about the three-sublattice 120° state. The spins of sublattices A, B
and C are rotated about y so that the ordered state points along z. With Pauli matrices σ
in these local axes, Eq. (2) is
    H = Σ_{i→j} [-½ (σᶻ_i σᶻ_j + σˣ_i σˣ_j) + (√3/2)(σᶻ_i σˣ_j - σˣ_i σᶻ_j) + σʸ_i σʸ_j],
where i→j runs from A to B, B to C and C to A. The unperturbed part is H0 = -½ Σ σᶻ_i σᶻ_j,
and everything else is multiplied by J⊥.

Ground-state energy, order parameter and structure factor in powers of J⊥. The paper goes
to order 11 (triangular) and 12 (kagome).
"""
import json
from math import sqrt
import glc

# Eq. (2) as S_i·J·S_j, with σ = 2S.
J = [[-2, 0, -2*sqrt(3)],
     [0, 4, 0],
     [2*sqrt(3), 0, -2]]

# In the local axes the ordered state is uniform, so the smallest unit cell is enough.
# Each bond is (i, j, cell of j). It points along (1, 0), (0, -1) or (-1, 1) of the
# triangular lattice, which leads from A to B, B to C or C to A.
lattices = {
    "tri": ([[0, 0]],
            [(0, 0, [1, 0]), (0, 0, [0, -1]), (0, 0, [-1, 1])]),
    "kag": ([[0, 0], [1/2, 0], [0, 1/2]],
            [(0, 1, [0, 0]), (1, 2, [0, 0]), (2, 0, [0, 0]),
             (1, 0, [1, 0]), (2, 1, [-1, 1]), (0, 2, [0, -1])]),
}
# Highest order for the energy and order parameter, and for the structure factor.
orders = {"tri": (11, 9), "kag": (10, 10)}

sigma_z = glc.spin([0, 0, 2])
data = {}
for lattice, (positions, bonds) in lattices.items():
    cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
    sites = [cell.add_site(r) for r in positions]
    model = glc.model(cell, spin=0.5)
    for i, j, shift in bonds:
        model.add_exchange(sites[i], sites[j], shift, J)

    def expansion(order):
        # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
        return glc.ising(model, axes=[[0, 0, 1]]*len(sites), order=order, algorithm="sites",
                         symmetry=True, limits={"max_clusters": 6_000_000})

    bulk_order, structure_order = orders[lattice]
    calc = expansion(bulk_order)
    calc.add_observable("M", sigma_z)
    result = calc.run(threads=8)
    data[lattice] = {"E": result.energy.coefficients, "M": result.expectation("M").coefficients}

    # S = Σ_i (<σᶻ_0 σᶻ_i> - <σᶻ_0><σᶻ_i>), Eq. (5), at zero momentum in the local axes.
    calc = expansion(structure_order)
    calc.add_static_structure_factor({"S": sigma_z})
    data[lattice]["S"] = calc.run(threads=8).variance("S", momentum=[0, 0]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
