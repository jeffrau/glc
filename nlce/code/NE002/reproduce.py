"""Rigol, Phys. Rev. E 90, 031301(R) (2014), Fig. 1, diagonal ensemble (DE).

Quench of a chain from the Néel state |↑↓↑↓...> to the XXZ chain with Pauli matrices, Eq. (5),
    H = J Σ_i (σˣ_i σˣ_{i+1} + σʸ_i σʸ_{i+1} + Δ σᶻ_i σᶻ_{i+1}).
The infinite-time averages of <σᶻ_1 σᶻ_2> and <σᶻ_1 σᶻ_3> come from a numerical linked cluster
expansion in chains of up to l sites: the sum through l is the result for l sites minus the
result for l - 1 sites. The paper goes to l = 18.

The paper starts from the even and odd superpositions of this Néel state and the reversed one,
|↓↑↓↑...>. Together they give the same averages as either Néel state alone. Here every second spin
is rotated by π about x. The initial state is then |↑↑↑↑...>, and σʸσʸ and σᶻσᶻ of neighbours
change sign.
"""
import json
import glc

data = {}
for Delta in (1, 4, 7, 10):
    model = glc.model()
    site = model.add_spin(0.5)
    # H/4J in terms of S = σ/2. The scale of H does not change an infinite-time average.
    first = model.add_exchange(site, site, [1], [[1, 0, 0], [0, -1, 0], [0, 0, -Delta]])
    second = model.add_exchange(site, site, [2], 0)  # no coupling, only names the pair

    # In one dimension the "rectangles" are the chains of neighbouring sites. Levels closer than
    # energy_tolerance count as degenerate and keep their coherence. It is set by hand because at
    # Δ = 10 GLC cannot tell on its own which levels are degenerate.
    calc = glc.diagonal_ensemble_nlce(model, initial=glc.spin_product([0, 0, 1]), order=13,
                                      expansion=glc.rectangles(), arithmetic="double",
                                      energy_tolerance=5e-12)
    zz = [[0, 0, 0], [0, 0, 0], [0, 0, 4]]  # σᶻσᶻ = 4 SᶻSᶻ, with the sign from the rotation
    calc.add_expectation("first", glc.bond_operator(first.bond, [[-c for c in row] for row in zz]))
    calc.add_expectation("second", glc.bond_operator(second.bond, zz))
    result = calc.run(threads=8)
    data[Delta] = {pair: {l: result.expectation(pair).at_order(l)[0] for l in range(10, 14)}
                   for pair in ("first", "second")}

with open("result.json", "w") as f:
    json.dump(data, f)
