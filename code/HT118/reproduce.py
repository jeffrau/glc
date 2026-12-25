"""Stolze and Brandt, Z. Phys. B 77, 111 (1989), Table 1. Spin-1/2 XYZ model on the square lattice.

    H = -1/2 Σ_<kl> (Jx σˣ_k σˣ_l + Jy σʸ_k σʸ_l + Jz σᶻ_k σᶻ_l)
At infinite temperature the correlations have the short-time expansion, Eq. (II.3),
    <σᶻ_0(t) σᶻ_r(0)> = Σ_l (-1)ˡ M_2l(r) t²ˡ / (2l)!
GLC returns the moments M. They are calculated through order ten for r = (m, n) with
0 ≤ m ≤ n and m + n ≤ 5. The others follow by symmetry or vanish.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# M_2l is a homogeneous polynomial of degree 2l in the couplings. With Jx = 1 it has at most
# 66 terms in Jy and Jz. These 121 points determine them.
data = []
for Jy in range(-5, 6):
    for Jz in range(-5, 6):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2*Jy, 0], [0, 0, -2*Jz]])
        calc = glc.frequency_moments(model, order=10)
        calc.add_observable("z", glc.spin([0, 0, 2]))  # σᶻ = 2 Sᶻ
        result = calc.run()
        data.append({"Jy": Jy, "Jz": Jz,
                     "M": {f"r{m}{n}": result.frequency_correlation("z", delta=[m, n]).real
                           for m in range(3) for n in range(m, 6 - m)}})

with open("result.json", "w") as f:
    json.dump(data, f)
