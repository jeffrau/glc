"""Tahir-Kheli and Kawasaki, phys. stat. sol. (b) 79, 413 (1977). Paramagnet with diluted sites.

    H = -Σ_{i,j} m_i m_j [J₀ Sᶻ_i Sᶻ_j + J₊ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  Eq. (1).
The sum runs over i and j separately, so each nearest-neighbour bond counts twice. m_i is 1 on
a magnetic site and 0 on an empty one, at random, with mean m. Here S = 1/2 and J₊ = 1.
Second and fourth frequency moments of Sˣ and Sᶻ per site at infinite temperature, for
different values of Δ = J₀/J₊ on the sc, bcc and fcc lattices.

Dilution is part of the local space here. A site has n states, namely spin up, spin down and n-2
states without a spin. All are equally likely at infinite temperature and H does not mix them,
so the trace is the average over random dilution with m = 2/n.
"""
import json
import glc

spin_half = {"x": [[0, 1/2], [1/2, 0]], "y": [[0, -1j/2], [1j/2, 0]], "z": [[1/2, 0], [0, -1/2]]}
lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
data = {}
for n in [2, 3, 4]:  # m = 1, 2/3 and 1/2
    zero = [[0]*n for _ in range(n)]
    # The spin operators vanish on the states without a spin.
    operators = {axis: [[S[a][b] if a < 2 and b < 2 else 0 for b in range(n)] for a in range(n)]
                 for axis, S in spin_half.items()}
    for lattice, vectors in lattices.items():
        for Delta in [0, 0.5, 1, 2, -1]:
            cell = glc.unit_cell(*vectors)
            model = glc.model(cell)
            site = model.add_local(zero, operators, [0, 0, 0])
            bonds = glc.neighbours(cell)
            for axis, J in [("x", 1), ("y", 1), ("z", Delta)]:
                model.add_product(bonds, axis, axis, -2*J)

            calc = glc.frequency_moments(model, order=4)
            for axis in "xz":
                calc.add_observable(axis, glc.operator(site, axis))
            result = calc.run()
            # K = i/4 of the first primitive reciprocal lattice vector.
            for i in range(3):
                for axis in "xz":
                    M = result.frequency_moments(axis, momentum=[i/4, 0, 0], per="cell").real
                    data[f"{n},{lattice},{Delta},{i},{axis}"] = {"2": M[2], "4": M[4]}

with open("result.json", "w") as f:
    json.dump(data, f)
