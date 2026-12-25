"""Hunter et al., J. Magn. Magn. Mater. 140–144, 1513 (1995), Table 1.

Ising ferrimagnet on the spinel lattice, with spin S' on the A sites, spin S on the B sites
and exchange J between nearest A and B sites,
    H = -J Σ_<AB> Sᶻ_A Sᶻ_B.
The paper does not write H out. Its first coefficient, b₁ = 8XY/9 with X = S(S+1) and
Y = S'(S'+1), fixes the sign and the factor. Series in J/kT for the uniform susceptibility
along z per spin, with gμ_B = 1. The paper gives it for any S and S'. It is calculated here
for nine pairs, which determine the paper's polynomials in X and Y (see compare.py).
"""
import json
import glc

# Two A sites and four B sites, with coordinates in units of a/8.
cell = glc.unit_cell([0, 4, 4], [4, 0, 4], [4, 4, 0])
A = [cell.add_site(r) for r in ([1, 1, 1], [-1, -1, -1])]
B = [cell.add_site(r) for r in ([4, 4, 4], [4, 6, 6], [6, 4, 6], [6, 6, 4])]
AB_bonds = glc.neighbours(cell, shell=2)  # The nearest neighbours are pairs of B sites.

data = []
for S_A in (1/2, 1, 3/2):
    for S_B in (1/2, 1, 3/2):
        model = glc.model(cell, spin=dict.fromkeys(A, S_A) | dict.fromkeys(B, S_B))
        model.add_exchange(AB_bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        # The order counts two powers of 1/T that belong to the field,
        # so 6 gives the paper's last coefficient, b₄.
        calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs")
        calc.add_observable("Sz", glc.spin("z"))
        chi = calc.run().susceptibility("Sz").coefficients
        data.append({"S_A": S_A, "S_B": S_B, "T chi": list(chi[1:])})

with open("result.json", "w") as f:
    json.dump(data, f)
