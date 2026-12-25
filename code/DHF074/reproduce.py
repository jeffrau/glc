"""Müller, Mikeska and Cavadini, J. Phys. Condens. Matter 15, 8513 (2003), cond-mat/0312042.

Alternating spin-1/2 chain, Eq. (5),
    H = J Σ_n [S1(n)·S2(n) + λ S2(n)·S1(n+1)],   J = 1.
Neutron intensity of the one-triplet excitation, I(q) = |<t|Sᶻ(q)|0>|² summed over the
triplet, through order 10 in λ about isolated dimers. It depends on two phases, qa and qd,
where a is the distance between dimers and d joins the two spins of a dimer.
"""
import json
import glc

# d points along a second axis, so that qa and qd can be varied independently.
cell = glc.unit_cell([1])
spin1, spin2 = cell.add_site([0, 0]), cell.add_site([0, 1])
model = glc.model(cell, spin=0.5)
model.add_exchange(spin1, spin2, [0], 1)
model.add_exchange(spin2, spin1, [1], 1)

# The exchange inside a dimer is the unperturbed part. The other is multiplied by λ.
calc = glc.local_product(model, blocks=[[spin1, spin2]], order=10)
calc.add_excitations()
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
result = calc.run(threads=8)

# Points (qa, qd)/2π. The grid separates the harmonics of Eqs. (8) and (10). In the figures
# 0 ≤ qa ≤ 8π and d is parallel to a, with d/a = 1/2 in Fig. 1 and 2/3 in Fig. 2.
points = {
    "grid": [[i/12, j/4] for i in range(12) for j in range(4)],
    "figure 1": [[4*i/749, 4*i/749 * 1/2] for i in range(750)],
    "figure 2": [[4*i/749, 4*i/749 * 2/3] for i in range(750)],
}
# Series in λ for the intensity per spin.
data = {name: [point.total_weight_series("Sz").coefficients for point in result.spectrum(q)]
        for name, q in points.items()}

with open("result.json", "w") as f:
    json.dump(data, f)
