"""Roldan, McCoy and Perk, Physica A 136, 255 (1986), Eqs. (2.5)-(2.10). Spin-1/2 XYZ chain.

    H = -1/2 Σ_l (Jx σˣ_l σˣ_{l+1} + Jy σʸ_l σʸ_{l+1} + Jz σᶻ_l σᶻ_{l+1})
At infinite temperature the correlations have the short-time expansion, Eq. (2.1),
    <σᶻ_0(t) σᶻ_n(0)> = Σ_l (-1)ˡ M_2l(n) t²ˡ / (2l)!
GLC returns the moments M. They are calculated through order ten. They vanish for n > 5.
"""
import json
import glc

# M_2l is a homogeneous polynomial of degree 2l in the couplings. With Jx = 1 it has at most
# 66 terms in Jy and Jz. These 121 points determine them.
data = []
for Jy in range(-5, 6):
    for Jz in range(-5, 6):
        chain = glc.model()
        spin = chain.add_spin(0.5)
        chain.add_exchange(spin, spin, [1], [[-2, 0, 0], [0, -2*Jy, 0], [0, 0, -2*Jz]])
        calc = glc.frequency_moments(chain, order=10)
        calc.add_observable("z", glc.spin([0, 0, 2]))  # σᶻ = 2 Sᶻ
        result = calc.run()
        data.append({"Jy": Jy, "Jz": Jz,
                     "M": [result.frequency_correlation("z", delta=[n]).real for n in range(6)]})

with open("result.json", "w") as f:
    json.dump(data, f)
