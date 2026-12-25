"""Hida, J. Phys. Soc. Jpn. 67, 1540 (1998). Frustrated spin-1/2 square-lattice bilayer, Eq. (2.1),

    H = J1 Σ_<ij>nn (S^A_i·S^A_j + S^B_i·S^B_j) + J2 Σ_<ij>nnn (S^A_i·S^A_j + S^B_i·S^B_j)
        + J3 Σ_i S^A_i·S^B_i,
where A and B are the two layers. Triplet energy at Q = (π,π) and (π,0) for several α = J2/J1,
expanded to sixth order in z = J1/J3 about interlayer dimers. Energies are in units of J3.
"""
import json
import glc

data = {}
for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
    cell = glc.unit_cell([1, 0], [0, 1])
    a, b = cell.add_site([0, 0]), cell.add_site([0, 0])  # layers A and B
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)  # J3
    for site in (a, b):
        for shift in ([1, 0], [0, 1]):
            model.add_exchange(site, site, shift, 1)  # J1
        for shift in ([1, 1], [1, -1]):
            model.add_exchange(site, site, shift, alpha)  # J2

    # Exchange inside a dimer is the unperturbed part. The rest is multiplied by z.
    calc = glc.local_product(model, blocks=[[a, b]], order=6)
    calc.add_excitations()
    result = calc.run(threads=8)
    neel, = result.branches([1/2, 1/2])
    collinear, = result.branches([1/2, 0])
    data[alpha] = {"N": neel.energy.coefficients, "C": collinear.energy.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
