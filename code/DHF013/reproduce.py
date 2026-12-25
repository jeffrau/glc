"""Zheng, Hamer and Oitmaa, Phys. Rev. B 60, 6608 (1999). Model for SrCu2(BO3)2.

    H = J Σ_nn S_i·S_j + J' Σ_nnn S_i·S_j,  spin 1/2, Eq. (1), with J = 1 and x = J'/J.
The J bonds are dimers, horizontal and vertical in turn, and the J' bonds join neighbouring
dimers. This is the Shastry-Sutherland lattice. Tables are numbered as in the preprint,
arXiv:cond-mat/9811030. The journal prints only the table of the susceptibility.
Three expansions are done here.
  neel      Ising expansion about the Néel state in λ, Eqs. (4) and (5) with t = 0, Table II
  thermal   high-temperature series of ln Z and of the uniform susceptibility, for Table III
  triplet   energy of one triplet in powers of x about singlets on the dimers, Table I
"""
import json
import glc

# The dimer centres form a square lattice of unit spacing. A cell has the horizontal dimer a-b
# at the origin and the vertical dimer c-d at (1, 0). The J' bonds are the shortest ones.
# The order of the two spins sets the sign of a singlet, and so the sign of a hop between a
# horizontal and a vertical dimer. The paper does not state its choice. With a left of b and c
# below d the hops have the signs of Table I. The bands do not depend on this.
cell = glc.unit_cell([1, 1], [-1, 1], coordinates="cartesian")
a, b, c, d = [cell.add_site(r) for r in ([-0.5, 0], [0.5, 0], [1, -0.5], [1, 0.5])]

def model(x):
    m = glc.model(cell, spin=0.5)
    m.add_exchange(a, b, [0, 0], 1)
    m.add_exchange(c, d, [0, 0], 1)
    m.add_exchange(glc.neighbours(cell), x)
    return m

data = {"neel": {}, "thermal": {}}

# The Néel state has both spins up on a horizontal dimer and both down on a vertical one. The
# terms Sᶻ_i Sᶻ_j are unperturbed and λ multiplies the terms Sˣ_i Sˣ_j + Sʸ_i Sʸ_j.
neel = [1, 1, -1, -1]
for x in [0.7, 0.8, 1, 2]:
    calc = glc.ising(model(x), axes=[[0, 0, s] for s in neel], order=9, algorithm="sites")
    calc.add_observable("M", glc.spin("z", weights=neel))
    result = calc.run()
    data["neel"][x] = {"energy": result.energy.coefficients,
                       "M": result.expectation("M").coefficients}

# The coefficient of βᵐ in ln Z is a polynomial of degree m in x. Eleven values of x determine
# it through β¹⁰. The order counts two powers of β that belong to the field.
for x in range(11):
    # There are 498,540 clusters that differ by symmetry. The default limit is 100,000.
    calc = glc.high_temperature(model(x), order=10, arithmetic="rational", symmetry=True,
                                limits={"max_clusters": 1_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data["thermal"][x] = {"ln Z": [str(y) for y in result.log_partition().coefficients],
                          "chi": [str(y) for y in result.susceptibility("Sz").coefficients]}

# Exchange inside a block is the unperturbed part. The rest is multiplied by x. The paper goes
# to x¹⁵, here x¹⁰.
calc = glc.local_product(model(1), blocks=[[a, b], [c, d]], order=10)
calc.add_excitations()
result = calc.run()

# Hops of a triplet that starts on the horizontal dimer at the origin and ends on the dimer at
# (m, n). States 0, 1, 2 are the triplet on a-b and 3, 4, 5 the same three on c-d.
hopping = []
for (start, end, (i, j, _)), series in result.hopping.items():
    if start == 0 and end in (0, 3):
        m, n = i - j + end//3, i + j
        hopping.append([m, n, [t.real for t in series]])

# Energies of the two bands on a grid of momenta with kx + ky ≤ π, in units of 2π. The cell
# vectors are (1, 1) and (-1, 1).
momenta = [[i/16, j/16] for i in range(9) for j in range(9 - i)]
bands = result.band_branches([[kx + ky, ky - kx] for kx, ky in momenta])
data["triplet"] = {"hopping": hopping, "momenta": momenta,
                   "bands": [[branch["energy"] for branch in point["branches"]] for point in bands]}

with open("result.json", "w") as f:
    json.dump(data, f)
