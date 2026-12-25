"""Ditzian, Phys. Lett. A 34, 409 (1971). Spin-1/2 XY model on the fcc lattice.

    H = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
Frequency moments of the autocorrelation <σˣ_0(t) σˣ_0(0)> with σˣ = 2Sˣ,
    M_n = <σˣ [H, [H, ... [H, σˣ]]]>  with n commutators,
in powers of K = J/k_B T. The paper gives M_n through K⁸⁻ⁿ, except for M_6.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
spin = glc.spin([2, 0, 0])

data = {}
for n in range(1, 6):
    calc = glc.high_temperature(model, order=8-n, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_frequency_moments({"x": spin}, powers=[n])
    result = calc.run(threads=8)
    data[n] = result.frequency_moment_at("x", n, delta=[0, 0, 0]).coefficients_text

# M_7 is needed only to first order in K. Detailed balance, S(-ω) = exp(-ω/k_B T) S(ω), gives
# M_7 = K M_8/2 + O(K²) with M_8 at infinite temperature. M_7 vanishes at K = 0.
calc = glc.frequency_moments(model, order=8)
calc.add_observable("x", spin)
M8 = calc.run().frequency_correlation("x", delta=[0, 0, 0]).real[8]
data[7] = [0, M8/2]

with open("result.json", "w") as f:
    json.dump(data, f)
