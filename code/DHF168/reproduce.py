"""Wu, Katsura, Li, Cai and Guan, Phys. Rev. B 105, 064419 (2022). Spin-S chain, Eq. (1),

    H = -Jxy Σ_j (Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1}) - Jz Σ_j Sᶻ_j Sᶻ_{j+1} - D Σ_j (Sᶻ_j)².
Three magnons on one site of the fully polarized state, Sᶻ = S-3 in place of S. Their energy to
fourth order in Jxy, with Jz = 1.
"""
import json
import glc

_, _, Sz = glc.spin_components()

data = {}
for name, S, D in [("S2 D1", 2, 1), ("S2 D1.5", 2, 1.5), ("S2 D2", 2, 2), ("S3/2 D1", 1.5, 1)]:
    model = glc.model()
    spin = model.add_spin(S, onsite=-D*Sz**2)
    model.add_exchange(spin, spin, [1], -1)
    # Jz and D are in the unperturbed part, and Jxy = 1 multiplies the expansion parameter.
    calc = glc.ising(model, axes=[[0, 0, 1]], order=4)
    calc.add_excitations(levels=[[3]])  # Sᶻ lowered by 3
    # GLC divides its memory limit by the number of threads. For S = 2 a share of 1/8 is too small.
    hopping = calc.run(threads=4).hopping
    # Amplitudes for the three magnons to stay on their site and to move by one site.
    data[name] = {"stay": [c.real for c in hopping[0, 0, (0, 0, 0)]],
                  "move": [c.real for c in hopping[0, 0, (1, 0, 0)]]}

with open("result.json", "w") as f:
    json.dump(data, f)
