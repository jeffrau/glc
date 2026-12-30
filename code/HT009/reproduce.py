"""Lohmann, Schmidt and Richter, Phys. Rev. B 89, 014415 (2014), arXiv:1309.0940.

    H = J Σ_<ij> S_i·S_j,  J = 1,
on the kagome and pyrochlore lattices. Series in β for the heat capacity and uniform
susceptibility per spin. Appendices B (pyrochlore) and C (kagome) of the preprint give the
coefficients through β¹⁰ as polynomials in S(S + 1).
"""
import json
from math import sqrt
import glc

kagome = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for r in ([0, 0], [1/2, 0], [0, 1/2]):
    kagome.add_site(r)
pyrochlore = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    pyrochlore.add_site(r)

data = {}
# χ through βⁿ takes order n + 1, since χ enters log Z as βχh²/2.
# The number in "kagome_" is 2S.
for name, cell, S, order in [("kagome_1", kagome, 0.5, 11),
                             ("kagome_2", kagome, 1, 11),
                             ("kagome_3", kagome, 1.5, 9),
                             ("pyrochlore_S0.5", pyrochlore, 0.5, 11),
                             ("pyrochlore_S1", pyrochlore, 1, 10)]:
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), 1)
    # The largest runs need over 100,000 clusters. For S > 1/2 they also need over 8 GiB of local workspace.
    limits = {"max_clusters": 4_000_000}
    if S > 0.5:
        limits["max_local_workspace_bytes"] = 16 * 2**30
    # Exact fractions are available for S = 1/2.
    calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits,
                                arithmetic="rational" if S == 0.5 else "floating")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=2)
    data[name] = {"C": result.heat_capacity().coefficients,
                  "chi": result.susceptibility("Sz").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # writes fractions as text
