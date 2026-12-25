"""McFadden and Tahir-Kheli, Phys. Rev. B 1, 3649 (1970). Moments of an anisotropic paramagnet.

Eq. (1.1) of the paper is
    H = -Σ_gp [I0(gp) Sᶻ_g Sᶻ_p + I₊(gp) (Sˣ_g Sˣ_p + Sʸ_g Sʸ_p)].
The sum counts each pair twice, so one bond contributes -2 I0 SᶻSᶻ - 2 I₊ (SˣSˣ + SʸSʸ).

Chain with first and second neighbours and I0(1) = 1. The moments <ωⁿ> of the spectral function
F(K, ω) of the anticommutator <[S(t), S(t')]₊>, Eqs. (2.1) and (2.7), at infinite temperature.
They follow exactly from n commutators with H. Here n = 0, 2 and 4.
"""
import json
import glc

data = {}
for S in [0.5, 1, 1.5]:
    # I₊ on first neighbours, then I0 and I₊ on second neighbours.
    for Iplus1, I02, Iplus2 in [(1, 0, 0), (0.5, 0, 0), (1, 0.5, 0.5), (0.5, -1, 0.25),
                                (0, 0.5, 1)]:
        model = glc.model()  # a chain
        model.add_spin(S)
        for shell, I0, Iplus in [(1, 1, Iplus1), (2, I02, Iplus2)]:
            bonds = glc.neighbours(model.cell, shell=shell)
            model.add_exchange(bonds, [[-2*Iplus, 0, 0], [0, -2*Iplus, 0], [0, 0, -2*I0]])

        calc = glc.frequency_moments(model, order=4)
        for axis in "xz":
            calc.add_observable(axis, glc.spin(axis))
        result = calc.run()
        for i in range(5):  # K = 0, π/4, π/2, 3π/4, π
            for axis in "xz":
                moments = result.frequency_moments(axis, momentum=[i/8])
                # At infinite temperature the anticommutator is twice <S(t) S(t')>.
                data[f"{S},{Iplus1},{I02},{Iplus2},{i},{axis}"] = [2*m for m in moments.real[::2]]

with open("result.json", "w") as f:
    json.dump(data, f)
