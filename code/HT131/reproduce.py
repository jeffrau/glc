"""Tucker, J. Phys. C 11, 3273 (1978). Frequency moments of a diluted anisotropic magnet.

    H = -½ Σ_mn [J0(R_mn) Sᶻ_m Sᶻ_n + J₊(R_mn) S⁺_m S⁻_n] c_m c_n - D Σ_n (Sᶻ_n)² c_n,
where c_n = 1 on an occupied site and 0 on a vacancy. The first sum counts each pair twice,
so one bond contributes -J0 SᶻSᶻ - J₊ (SˣSˣ + SʸSʸ).

Chain with first and second neighbours, Sec. 3.1. J0(1) = 1 and, in the paper's notation,
    G = J₊(1),  H = J0(2),  L = J₊(2),  F = D.
Spin one at infinite temperature. The moments of the spin correlation function, Eqs. (2)-(3),
    ω̄ⁿ = ∫dω ωⁿ C(k, ω),  ħ = 1,
follow exactly from n commutators with the Hamiltonian. Here n = 0, 2 and 4.
"""
import json
import numpy as np
import glc

data = {}
# At infinite temperature all states of a site are equally likely. With three spin states and
# the rest without a spin, a site is occupied with probability c = 3/states. This is the
# average over vacancies at concentration c.
for states in [3, 4, 6]:  # c = 1, 3/4, 1/2
    Sx = np.pad([[0, 1, 0], [1, 0, 1], [0, 1, 0]], (0, states-3)) / np.sqrt(2)
    Sy = np.pad([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], (0, states-3)) / np.sqrt(2)
    Sz = np.pad(np.diag([1, 0, -1]), (0, states-3))
    spin = {"x": Sx.tolist(), "y": Sy.tolist(), "z": Sz.tolist()}

    for G, H, L, F in [(1, 0, 0, 0), (0.5, 0, 0, 1), (1, 0.5, 0.5, 0), (0.5, -1, 0.25, -0.5),
                       (0, 0.5, 1, 0.5)]:
        model = glc.model()  # a chain
        site = model.add_local((-F*Sz@Sz).tolist(), spin)
        for axis, J1, J2 in [("x", G, L), ("y", G, L), ("z", 1, H)]:
            model.add_product(site, axis, site, axis, [1], -J1)  # first neighbours
            model.add_product(site, axis, site, axis, [2], -J2)  # second neighbours

        calc = glc.frequency_moments(model, order=4)
        for axis in "xz":
            calc.add_observable(axis, glc.operator(site, axis))
        result = calc.run()
        for i in range(5):  # k a = 0, π/4, π/2, 3π/4, π
            for axis in "xz":
                # Per lattice site, occupied or not, as in Eq. (3).
                moments = result.frequency_moments(axis, momentum=[i/8], per="cell")
                data[f"{states},{G},{H},{L},{F},{i},{axis}"] = moments.real[::2]

with open("result.json", "w") as f:
    json.dump(data, f)
