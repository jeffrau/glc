"""Sushkov, Oitmaa and Zheng, Phys. Rev. B 66, 054401 (2002), cond-mat/0111025, Figs. 1 to 3.

Spin-1/2 J1-J2 antiferromagnet on the square lattice, each bond counted once, Eq. (3),
    H = J1 Σ_nn S_i·S_j + J2 Σ_nnn S_i·S_j,   g = J2/J1,  J1 = 1.
Response of the Néel state to three fields on the bonds, Eqs. (7) and (9),
    F_dz = f Σ_ij (-1)ⁱ Sᶻ_ij Sᶻ_i+1,j                                        longitudinal
    F_d⊥ = f Σ_ij (-1)ⁱ (Sˣ_ij Sˣ_i+1,j + Sʸ_ij Sʸ_i+1,j)                     transverse
    F_p  = f Σ_ij (-1)ⁱ⁺ʲ (Sˣ_ij Sˣ_i+1,j+1 + Sʸ_ij Sʸ_i+1,j+1)               plaquette
to seventh order in λ, which multiplies the transverse exchange. The first is evaluated at the
twelve couplings of Fig. 1, the other two at g = 0.1 only.
"""
import json
import glc

def diag(x, y, z):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]

data = {"longitudinal": {}}

# Longitudinal field. The cell of 2 × 2 sites holds the Néel state and the field.
cell = glc.unit_cell([2, 0], [0, 2])
a, b, c, d = [cell.add_site(p) for p in ([0, 0], [1, 0], [0, 1], [1, 1])]
bonds = [cell.bond(a, b, [0, 0]), cell.bond(b, a, [1, 0]),
         cell.bond(c, d, [0, 0]), cell.bond(d, c, [1, 0])]
F_dz = glc.bond_operator(bonds, tensors=[diag(0, 0, sign) for sign in (1, -1, 1, -1)])
for g in [0.05, 0.1, 0.15, 0.2, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    model.add_exchange(glc.neighbours(cell, 2), g)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1], [0, 0, -1], [0, 0, 1]], order=7,
                     algorithm="sites", symmetry=True, limits={"max_clusters": 4_000_000})
    calc.add_static_response(F_dz)
    data["longitudinal"][g] = calc.run(threads=8).static_response().susceptibility.coefficients

# Transverse fields. With clusters of sites GLC gives no response to a field that changes two
# spins at once, so take f = λt. This only adds ±t to the transverse exchange of some bonds. A
# term f² λⁿ in the energy is then t² λⁿ⁺², and seventh order needs the energy to order nine.
#
# A turn of one sublattice by π about y makes the Néel state uniform. The exchange between
# nearest neighbours becomes diag(-1, 1, -1). Diagonal neighbours are on the same sublattice.
g = 0.1

def dimer(t):
    cell = glc.unit_cell([2, 0], [0, 1])
    a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
    model = glc.model(cell, spin=0.5)
    for i, j, x, sign in [(a, b, 0, 1), (b, a, 1, -1)]:
        J = 1 + sign*t
        model.add_exchange(i, j, [x, 0], diag(-J, J, -1))
        model.add_exchange(i, i, [0, 1], diag(-1, 1, -1))
        for y in (1, -1):
            model.add_exchange(i, j, [x, y], g)
    return model

def plaquette(t):
    cell = glc.unit_cell([1, 1], [1, -1])
    a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
    model = glc.model(cell, spin=0.5)
    for i, sign in [(a, 1), (b, -1)]:
        J = g + sign*t
        model.add_exchange(i, i, [1, 0], diag(J, J, g))
        model.add_exchange(i, i, [0, 1], g)
    for cell_of_b in ([0, 0], [-1, -1], [-1, 0], [0, -1]):
        model.add_exchange(a, b, cell_of_b, diag(-1, 1, -1))
    return model

for name, field, t_values in [("transverse", dimer, [0, 0.15, 0.3, 0.45, 0.6, 0.75]),
                              ("plaquette", plaquette, [0, 0.05, 0.1, 0.15, 0.2, 0.25])]:
    energies = []
    for t in t_values:
        calc = glc.ising(field(t), axes=[[0, 0, 1], [0, 0, 1]], order=9, algorithm="sites",
                         symmetry=True, limits={"max_clusters": 6_000_000})
        energies.append(calc.run(threads=8).energy.coefficients)
    data[name] = {"t": t_values, "energy": energies}

with open("result.json", "w") as f:
    json.dump(data, f)
