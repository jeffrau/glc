"""Gelfand, Singh and Huse, Phys. Rev. B 40, 10801 (1989). Spin-1/2 J1-J2-J3 model on
the square lattice.

Eq. (2.1), with J1 = 1. A dimer covering D of the nearest-neighbour bonds is the unperturbed
part and all other bonds carry λ,
    H = Σ_{ij in D} S_i·S_j
        + λ [ Σ_{ij not in D} S_i·S_j + J2 Σ_2nd S_i·S_j + J3 Σ_3rd S_i·S_j ],
over nearest, second and third neighbours. Ground-state energy per spin and spin
correlations along the dimers, to order λ⁵.
"""
import json
import glc

# Horizontal dimers. Those of the next row lie directly above, or are shifted by one site.
coverings = {"columnar": [[2, 0], [0, 1]], "staggered": [[2, 0], [1, 1]]}

# Covering, J2, J3, order in λ, and whether the correlations are needed.
runs = (
    # Table I
    [("columnar", J2, J3, 5, True) for J2, J3 in [(0.5, 0), (0.6, 0), (0.4, 0.2), (0.5, 0.25)]]
    # Fig. 6
    + [(covering, 0, J3, 5, False) for covering in coverings for J3 in [0.3, 0.4, 0.5, 0.6]]
    # Fig. 7, which also has J2 = 0.5 and 0.6
    + [("columnar", J2, 0, 4, True) for J2 in [0.4, 0.7]]
)
data = {}
for covering, J2, J3, order, correlations in runs:
    cell = glc.unit_cell(*coverings[covering])
    a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    if J2:
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
    if J3:
        model.add_exchange(glc.neighbours(cell, shell=3), J3)

    calc = glc.local_product(model, blocks=[[a, b]], order=order, symmetry=True)
    if correlations:
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
    result = calc.run(threads=8)

    run = {"energy": result.energy.coefficients}
    if correlations:
        # <Sᶻ Sᶻ> inside a dimer and between neighbouring dimers of one row.
        run["inside"] = [c.real for c in result.physical_correlation("Sz", a, b)]
        run["between"] = [c.real for c in result.physical_correlation("Sz", b, a, [1, 0])]
    data[f"{covering} J2={J2} J3={J3}"] = run

with open("result.json", "w") as f:
    json.dump(data, f)
