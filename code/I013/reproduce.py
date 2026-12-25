"""Zheng, Fjærestad, Singh, McKenzie and Coldea, Phys. Rev. B 74, 224420 (2006).

Spin-1/2 antiferromagnet on the triangular lattice, H = Σ_<ij> S_i·S_j, in the 120° state.
The spins order in the xz plane and turn by q = 2π/3 along the diagonal bonds of the
paper's Fig. 1, and by 2q along the horizontal ones. In axes that turn with them the
state is a ferromagnet and a bond with turning angle a is, Eqs. (3)-(5),
    Sʸ_i Sʸ_j + cos a (Sˣ_i Sˣ_j + Sᶻ_i Sᶻ_j) + sin a (Sᶻ_i Sˣ_j - Sˣ_i Sᶻ_j).
The unperturbed part is H0 = Σ cos a Sᶻ_i Sᶻ_j - t Σ_i (Sᶻ_i - 1/2). The rest, with +t,
is multiplied by λ, so the field t drops out at λ = 1, Eqs. (6)-(8).

Energy and sublattice magnetization for t = 0 and 1 (Table I, here through λ¹¹),
and the magnon hopping amplitudes for t = 1 (Table II, through λ⁹).
"""
import json
from math import cos, pi, sin, sqrt
import glc

cell = glc.unit_cell([1/2, sqrt(3)/2], [1/2, -sqrt(3)/2])
site = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
q = 2*pi/3
for bond, a in [([1, 1], 2*q), ([1, 0], q), ([0, 1], q)]:  # the first is horizontal
    model.add_exchange(site, site, bond, [[cos(a), 0, -sin(a)], [0, 1, 0], [sin(a), 0, cos(a)]])

def expansion(order, t):
    # Order 11 needs 2.2 million clusters, above the default limit of 100,000.
    return glc.ising(model, axes=[[0, 0, 1]], order=order, auxiliary_field=t,
                     algorithm="sites", symmetry=True, limits={"max_clusters": 3_000_000})

data = {}
for t in [0, 1]:
    calc = expansion(11, t)  # The paper goes to 13.
    calc.add_observable("M", glc.spin("z"))
    result = calc.run(threads=8)
    data[f"triangular_t{t}"] = {"energy": result.energy.coefficients,
                                "M": result.expectation("M").coefficients}

calc = expansion(9, 1)
calc.add_excitations()
data["hopping"] = [[r[:2], [c.real for c in series]]
                   for (_, _, r), series in calc.run(threads=8).hopping.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
