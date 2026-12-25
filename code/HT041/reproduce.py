"""Schmidt, Lohmann and Richter, arXiv:1012.4166. High-temperature series for any Heisenberg model.

    H = Σ_{μ<ν} J_μν s_μ·s_ν
The paper gives the series of ln Z and of χ = β <(Σ_μ sᶻ_μ)²> for arbitrary exchanges and
spin s, both through β⁶. Here they are calculated per spin on the chain and the square lattice,
with exchange 1 between nearest neighbours and s = 1/2, 1, 3/2 and 2.
"""
import json
import glc

data = {}
for lattice, vectors in {"chain": [[1]], "square": [[1, 0], [0, 1]]}.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for s in [0.5, 1, 1.5, 2]:
        model = glc.model(cell, spin=s)
        model.add_exchange(glc.neighbours(cell), 1)
        # χ enters ln Z as βχh²/2, so χ through β⁵ takes order 6.
        calc = glc.high_temperature(model, order=6, symmetry=True)
        calc.add_observable("sz", glc.spin("z"))
        result = calc.run()
        data[f"{lattice} S={s}"] = {"logZ": result.log_partition().coefficients,
                                    "chi": result.susceptibility("sz").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
