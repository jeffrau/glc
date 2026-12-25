"""Ho-Ting-Hun and Oitmaa, J. Phys. A 9, 2125 (1976), Eqs. (1) and (7).

Ising model on the tetrahedron (pyrochlore) lattice with a four-spin interaction, σ = ±1,
    H = -J Σ_<ij> σ_i σ_j - J4 Σ_<klmn> σ_k σ_l σ_m σ_n,
where <klmn> are the corners of a tetrahedron. This gives what is needed for the susceptibility
per spin to first order in J4.

GLC takes pair couplings between signs. An extra sign τ = ±1 in the middle of each tetrahedron,
coupled with strength t to the corners, produces a four-spin interaction,
    Σ_τ exp(t τ M) = 2 cosh(t M),  M = σ_1 + σ_2 + σ_3 + σ_4,
    ln cosh(t M) = const + (t² - 8t⁴/3) P - 2t⁴ σ_1σ_2σ_3σ_4 + O(t⁶),
where P is the sum of σσ' over the six edges. The edges are the nearest-neighbour bonds, so the
term in P only changes J. compare.py subtracts it.
"""
import json
from itertools import combinations
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0])
spins = [cell.add_site(r) for r in ([0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0])]
taus = [cell.add_site(r) for r in ([1/2, 1/2, 1/2], [-1/2, -1/2, -1/2])]
# The corners of the two tetrahedra as (spin, cell).
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]

# χ = Σ_r <σ_0 σ_r> in powers of K = J/kT, for t = 0, K, ..., 4K. The order counts two powers
# of 1/kT that belong to the field, so 10 gives K⁸, or K⁴ next to t⁴. The coefficients are
# then polynomials of degree 4 in t², which five values of t determine.
# The paper goes to K¹⁵ next to J4.
chi = []
for t in range(5):
    model = glc.model(cell, spin=glc.classical_ising())
    for tau, corners in zip(taus, tetrahedra):
        for (i, a), (j, b) in combinations(corners, 2):
            model.add_exchange(spins[i], spins[j], [y - x for x, y in zip(a, b)], -1)
        if t:
            for i, a in corners:
                model.add_exchange(tau, spins[i], a, -t)
    calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
    # The field acts on the original spins only.
    calc.add_observable("sigma", glc.spin("z", weights=[1, 1, 1, 1, 0, 0]))
    result = calc.run(threads=8).susceptibility("sigma", per="cell")
    chi.append([str(c/4) for c in result.coefficients[1:]])

with open("result.json", "w") as f:
    json.dump(chi, f)
