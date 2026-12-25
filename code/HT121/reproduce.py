"""Morita, J. Math. Phys. 13, 1428 (1972), Table III and Tables V-VIII.

Heisenberg magnet with nearest-neighbour exchange, spin S,
    H = -2 Σ_<ij> [J⊥ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + J∥ Sᶻ_i Sᶻ_j].
Paper I of the series, Eq. (2.1), gives H as a sum over ordered pairs, hence the 2.
Short-time expansion of <Sᶻ_R(t) Sᶻ_0> at infinite temperature. The moments are
    σ⁽²ⁿ⁾(R) = <[H,[H,...[H, Sᶻ_R]...]] Sᶻ_0>  (2n commutators),
through 2n = 8 for spin 1/2 on the bcc lattice (Table III) and through 2n = 6 for any
spin on the chain, square, simple cubic and bcc lattices (Tables V-VIII).
"""
import json
import glc

lattices = {
    "chain":  [[1]],
    "square": [[1, 0], [0, 1]],
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
# The separations R in the tables. The bcc cube has edge 2.
separations = {
    "chain":  [[0], [1], [2], [3]],
    "square": [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [3, 0]],
    "sc":     [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0], [2, 1, 0], [3, 0, 0]],
    "bcc":    [[0, 0, 0], [1, 1, 1], [2, 0, 0], [2, 2, 0], [2, 2, 2], [3, 1, 1], [3, 3, 1],
               [3, 3, 3], [4, 0, 0], [4, 2, 0], [4, 2, 2], [4, 4, 0], [4, 4, 2], [4, 4, 4]],
}

# J⊥ = 1. The moments are polynomials in J∥² and in S(S+1)/3. At most four powers of J∥²
# and three powers of S(S+1)/3 occur, so these values fix the coefficients.
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    data[lattice] = {}
    for S in [0.5, 1, 1.5]:
        order = 8 if lattice == "bcc" and S == 0.5 else 6
        for Jpar in [0, 0.5, 1, 1.5]:
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, -2*Jpar]])
            calc = glc.frequency_moments(model, order=order)
            calc.add_observable("Sz", glc.spin("z"))
            result = calc.run()

            moments = {}
            for R in separations[lattice]:
                cells = R
                if lattice == "bcc":  # R in multiples of the primitive vectors
                    x, y, z = R
                    cells = [(y + z)//2, (z + x)//2, (x + y)//2]
                series = result.frequency_correlation("Sz", delta=cells)
                moments["".join(map(str, R))] = [c.real for c in series[::2]]
            data[lattice][f"S={S:g} J={Jpar:g}"] = moments

with open("result.json", "w") as f:
    json.dump(data, f)
