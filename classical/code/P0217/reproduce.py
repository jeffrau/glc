"""Stanley, Phys. Rev. 158, 537 (1967), Appendix B. Neutron scattering from a cubic spinel.

Classical Heisenberg model with A-B and B-B nearest-neighbour exchange,
    H = 2 Σ_<ij> J_ij S_i·S_j.
For unit spins the energies are in units of J_AB S_A S_B, so the A-B coupling is 1
and the B-B coupling is U = J_BB S_B / (J_AB S_A). Correlations through order four in 1/T.
"""
import json
import glc

# Positions in units of a = a0/8, one eighth of the cubic cell edge.
cell = glc.unit_cell([0, 4, 4], [4, 0, 4], [4, 4, 0])
A = [cell.add_site(p) for p in ([1, 1, 1], [-1, -1, -1])]
B = [cell.add_site(p) for p in ([4, 4, 4], [4, 6, 6], [6, 4, 6], [6, 6, 4])]
BB_bonds = glc.neighbours(cell, shell=1)  # distance √8
AB_bonds = glc.neighbours(cell, shell=2)  # distance √11
spins = {str(i): glc.spin("z", weights=[int(i == j) for j in range(6)]) for i in range(6)}

data = {}
# The coefficients are polynomials in U of degree four at most. Six values fix them.
for U in [0, 1, -1, 2, -2, 3]:
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(AB_bonds, 2)
    if U:
        model.add_exchange(BB_bonds, 2*U)
    # The default limit of 100,000 clusters is too small.
    calc = glc.high_temperature(model, order=4, symmetry=True, limits={"max_clusters": 5_000_000})
    calc.add_static_structure_factor(spins)
    result = calc.run()
    # Start from one A site and one B site. The others follow by symmetry.
    data[U] = [[i, j, shift, [c.real for c in series]] for i in (0, 2) for j in range(6)
               for shift, series in result.connected_correlations(str(i), str(j)).items()]

with open("result.json", "w") as f:
    json.dump(data, f)
