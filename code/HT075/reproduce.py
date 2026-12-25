"""Nagao and Miyagi, Prog. Theor. Phys. 55, 21 (1976), Tables I and II. Spin-1/2 chain.

With Pauli matrices (X, Y, Z) and time in units of ħ/J, Eq. (3) is
    H = (1/2) Σ_j (X_j X_{j+1} + Y_j Y_{j+1} + Z_j Z_{j+1}) = 2 Σ_j S_j·S_{j+1}.
Moments of the spin-pair correlation function at infinite temperature, Eq. (2),
    M_2n(l) = <Z_0 Lᵏ Z_l>,  k = 2n,  L A = [H, A],  through 2n = 16.
"""
import json
import glc

chain = glc.model()
site = chain.add_spin(0.5)
chain.add_exchange(site, site, [1], 2)

calc = glc.frequency_moments(chain, order=16)
calc.add_observable("Z", glc.spin([0, 0, 2]))  # Z = 2 Sᶻ
result = calc.run()

# Row l holds M_0(l), M_2(l), ..., M_16(l). Odd moments vanish, and so does M_2n(l) for l > n.
data = [result.frequency_correlation("Z", delta=[l]).real[::2] for l in range(9)]

with open("result.json", "w") as f:
    json.dump(data, f)
