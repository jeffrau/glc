"""Malinoski, Phys. Rev. B 8, 1170 (1973). Anisotropic Heisenberg chain, Eq. (2.1).

    H = -Σ_gw [I₊(gw) S⁺_g S⁻_w + I₀(gw) Sᶻ_g Sᶻ_w] - A Σ_j (Sᶻ_j)².
The sum counts every pair of sites twice, so each bond has
    -2 I₊ (Sˣ_g Sˣ_w + Sʸ_g Sʸ_w) - 2 I₀ Sᶻ_g Sᶻ_w.
Appendix B takes first and second neighbours, in units of I₀(1):
    G = I₊(1),  H = I₀(2),  L = I₊(2),  D = A.
Susceptibility and first frequency moment of the spin component along x and z at the
wavevectors K = 0, π/2 and π, in powers of β.
"""
import json
import glc

sx, sy, sz = glc.spin_components()
probes = {"x": glc.spin("x"), "z": glc.spin("z")}

data = {}
for S in (0.5, 1):
    for G, H, L, D in [(1, 0, 0, 0), (0.5, 0, 0, 1), (1, 0.5, 0.5, 0),
                       (0.5, -1, 0.25, -0.5), (0, 0.5, 1, 0.5)]:
        model = glc.model()
        a = model.add_spin(S, onsite=-D*sz**2)
        model.add_exchange(a, a, [1], [[-2*G, 0, 0], [0, -2*G, 0], [0, 0, -2]])
        model.add_exchange(a, a, [2], [[-2*L, 0, 0], [0, -2*L, 0], [0, 0, -2*H]])

        calc = glc.high_temperature(model, order=3)  # gives the susceptibility through β²
        calc.add_expectation(probes)
        for axis in probes:
            calc.add_susceptibility(axis, spatial=True)
        calc.add_frequency_moments(probes, powers=[1])
        result = calc.run()

        for i in range(3):  # K = iπ/2. GLC takes K/2π.
            for axis in probes:
                data[f"{S},{G},{H},{L},{D},{i},{axis}"] = {
                    "chi": result.susceptibility(axis, momentum=[i/4]).coefficients,
                    "M1": result.frequency_moment(axis, 1, momentum=[i/4]).coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
