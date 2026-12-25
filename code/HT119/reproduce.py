"""Morita, J. Math. Phys. 12, 2062 (1971), Tables IV-VI. Spin-1/2 XXZ model.

    H = -Σ_f Σ_g [J⊥ S⁻_f S⁺_g + J∥ Sᶻ_f Sᶻ_g],
with f and g nearest neighbours on the chain, the square lattice and the simple cubic lattice.
The double sum counts every bond twice, so
    H = -2 Σ_<fg> [J⊥ (Sˣ_f Sˣ_g + Sʸ_f Sʸ_g) + J∥ Sᶻ_f Sᶻ_g].
At infinite temperature the correlations have the short-time expansion, Eq. (2.6),
    <Sᶻ_i(t) Sᶻ_f(0)> = Σ_n (-1)ⁿ σ⁽²ⁿ⁾(R) t²ⁿ / (2n)!
GLC returns the moments σ, through order ten for the chain and eight for the others. J⊥ = 1.
"""
import json
import glc

lattices = {
    "line": [[1]],
    "square": [[1, 0], [0, 1]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
# The distances R in the tables.
distances = {
    "line": [[0], [1], [2], [3], [4], [5]],
    "square": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [1, 1], [2, 1], [3, 1], [2, 2]],
    "sc": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [1, 1, 0], [2, 1, 0],
           [3, 1, 0], [2, 2, 0], [1, 1, 1], [2, 1, 1]],
}

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    data[name] = []
    # A moment has at most five even powers of J∥. Five values separate them.
    for J in (0, 0.5, 1, 1.5, 2):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, -2*J]])
        calc = glc.frequency_moments(model, order=10 if name == "line" else 8)
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run()
        data[name].append({"J_parallel": J, "moments": [
            {"R": R, "sigma": result.frequency_correlation("Sz", delta=R).real}
            for R in distances[name]]})

with open("result.json", "w") as f:
    json.dump(data, f)
