"""Morita, Kobayashi, Katsura and Abe, Phys. Lett. A 32, 367 (1970), Eqs. (3) and (4).

Spin-1/2 magnet with nearest-neighbour exchange. Eq. (1) sums over every site i and all
of its neighbours, so each bond appears twice,
    H = Σ_i Σ_Δ (J⊥ S⁺_i S⁻_{i+Δ} + J∥ Sᶻ_i Sᶻ_{i+Δ})
      = 2 Σ_<ij> [J⊥ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + J∥ Sᶻ_i Sᶻ_j].
Short-time expansion of <Sᶻ_0(0) Sᶻ_0(t)> at infinite temperature, through t¹⁰ for the
chain and t⁶ for the square, simple cubic and bcc lattices.
"""
import json
import glc

lattices = {
    "line":   [[1]],
    "square": [[1, 0], [0, 1]],
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for Jpar in [0, 0.5, 1, 1.5, 2]:  # J∥/J⊥, with J⊥ = 1
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), [[2, 0, 0], [0, 2, 0], [0, 0, 2*Jpar]])
        calc = glc.frequency_moments(model, order=10 if lattice == "line" else 6)
        calc.add_observable("Sz", glc.spin("z"))
        # Moments <[H,[H,...[H, Sᶻ_0]...]] Sᶻ_0> with 0, 2, 4, ... commutators.
        moments = calc.run().frequency_correlation("Sz").real[::2]
        data[f"{lattice},{Jpar}"] = moments

with open("result.json", "w") as f:
    json.dump(data, f)
