"""Oitmaa and Gibberd, J. Phys. C 6, 2077 (1973), Eqs. (1), (12) and (17).

Ising model on the square lattice with a four-spin interaction, σ = ±1,
    H = -J Σ_<ij> σ_i σ_j - J4 Σ_<klmn> σ_k σ_l σ_m σ_n,
over all unit squares (model A) or alternate ones (model B). This gives what is needed for the
susceptibility per spin at J4 = 0 and to first order in J4.

GLC takes pair couplings between signs. An extra sign τ = ±1 in the middle of each square,
coupled with strength t to the corners, produces a four-spin interaction,
    Σ_τ exp(t τ M) = 2 cosh(t M),  M = σ_1 + σ_2 + σ_3 + σ_4,
    ln cosh(t M) = const + (t² - 8t⁴/3) P - 2t⁴ σ_1σ_2σ_3σ_4 + O(t⁶),
where P is the sum of σσ' over the six pairs of corners. A second set of runs has the term p P
on every square instead of the extra signs. It lets compare.py subtract the pair terms.
"""
import json
import glc
import glc.experimental as ex

# Pairs are (spin, spin, cell of the second), corners are (spin, cell).
lattices = {
    "A": dict(cell=([1, 0], [0, 1]), spins=[[0, 0]],
              edges=[(0, 0, [1, 0]), (0, 0, [0, 1])], squares_per_edge=2,
              diagonals=[(0, 0, [1, 1]), (0, 0, [1, -1])],
              corners=[(0, [0, 0]), (0, [1, 0]), (0, [0, 1]), (0, [1, 1])]),
    "B": dict(cell=([1, 1], [1, -1]), spins=[[0, 0], [1, 0]],
              edges=[(0, 1, [0, 0]), (0, 1, [-1, -1]), (0, 1, [0, -1]), (0, 1, [-1, 0])],
              squares_per_edge=1,
              diagonals=[(0, 0, [1, 0]), (1, 1, [0, -1])],
              corners=[(0, [0, 0]), (0, [1, 0]), (1, [0, 0]), (1, [0, -1])])}

def susceptibility(lattice, order, p=0, t=0):
    """Σ_j <σ_0 σ_j> in powers of K = J/kT, with p and t given in units of K."""
    cell = glc.unit_cell(*lattice["cell"])
    spins = [cell.add_site(position) for position in lattice["spins"]]
    field = [1]*len(spins)
    if t:
        tau = cell.add_site([1/2, 1/2])
        field.append(0)  # The field acts on the original spins only.
    model = glc.model(cell, spin=glc.classical_ising())
    for i, j, shift in lattice["edges"]:
        model.add_exchange(spins[i], spins[j], shift, -1 - lattice["squares_per_edge"]*p)
    if p:
        for i, j, shift in lattice["diagonals"]:
            model.add_exchange(spins[i], spins[j], shift, -p)
    if t:
        for i, shift in lattice["corners"]:
            model.add_exchange(tau, spins[i], shift, -t)
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("sigma", glc.spin("z", weights=field))
    chi = calc.run(threads=8).susceptibility("sigma", per="cell").coefficients
    return [str(c/len(spins)) for c in chi[1:]]

# The order counts two powers of 1/kT that belong to the field. H_0 is needed through K¹⁰.
# For H_1 through K⁵, two powers of p bring the order to 9 and four powers of t to 11.
# The coefficients are then polynomials of degree 7 in p and of degree 4 in t², which
# these values and the run at p = t = 0 determine.
data = {"J4 = 0": susceptibility(lattices["A"], 12)}
for model, lattice in lattices.items():
    data[model] = {"p": [susceptibility(lattice, 9, p=p) for p in range(1, 8)],
                   "t": [susceptibility(lattice, 11, t=t) for t in range(1, 5)]}

with open("result.json", "w") as f:
    json.dump(data, f)
