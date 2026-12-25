"""El Mendili and Zhitomirsky, arXiv:2611.08349v1 (2026). Single-ion bound states of magnons.

    Ĥ = J Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - D Σ_i (Sᶻ_i)² - H Σ_i Sᶻ_i,  J = 1,
Eq. (1), in a field H that polarizes every spin. The excitation is one site with Sᶻ = S - n,
that is n magnons on the same site. Expansion of its energy in λ.
"""
import json
import glc

H = 40  # large enough to polarize the spins in every case below
Sz = glc.spin_components()[2]

def excitation(vectors, S, D, n, order):
    """On-site energy of n magnons on one site, and the amplitude to hop to a neighbour."""
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=S, field=[0, 0, H])
    model.set_onsite(site, -D*Sz**2)
    bonds = glc.neighbours(cell)
    model.add_exchange(bonds, 1)

    # Sᶻ Sᶻ, D and H are the unperturbed part. The transverse exchange is multiplied by λ.
    calc = glc.ising(model, axes=[[0, 0, 1]], order=order)
    calc.add_excitations(levels=[[n]])
    hopping = calc.run().hopping
    return {"z": 2*len(bonds), "S": S, "D": D, "n": n,
            "onsite": [c.real for c in hopping[0, 0, (0, 0, 0)]],
            "hop": [c.real for c in hopping[0, 0, (1, 0, 0)]]}

chain = [[1]]
square = [[1, 0], [0, 1]]
triangular = [[1, 0], [1/2, 3**0.5/2]]

# One and two magnons. Eqs. (36)-(38) and (47) go to second order. Eq. (45) adds the third order
# for S = 1 and D > 0 on the triangular lattice.
data = []
for vectors in (chain, square, triangular):
    for D in (2, -2):
        for S in (1, 3/2, 2, 5/2, 3):
            order = 3 if vectors is triangular and S == 1 and D > 0 else 2
            for n in (1, 2):
                data.append(excitation(vectors, S, D, n, order))

# Three and four magnons on the chain. They first hop at order n.
for S, n in [(3/2, 3), (2, 3), (2, 4)]:
    data.append(excitation(chain, S, D=2, n=n, order=n))

with open("result.json", "w") as f:
    json.dump(data, f)
