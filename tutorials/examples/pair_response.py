"""Exclusive two-particle Sxx in the transverse-field Ising chain."""

import glc

order = 6
cfg = glc.load_example("tfim_chain")
cfg["expansion"].update(two_particle=True, order=order, evaluate_at=.5,
                        momenta=[[0], [.25], [.5]])
cfg["limits"] = {"max_states": 2**(order+1)}
cfg["dynamics"] = {"probes": [dict(cfg["observable"], name="Sx")]}
result = glc.run(cfg, threads=1)

print("Order", result.order)
print("Integrated weight series at K=0", result.series("two_particle_weight_q0_probe0").coefficients)
grid = [2 + i/4 for i in range(17)]
point, = result.pair_spectrum([[0]], at=.5, cutoff=128, frequencies=grid, eta=.12)
print("Spectral sum residual", point["response"]["sum_rule_residual"])
print("omega    Sxx(K=0, omega)")
for w, intensity in zip(grid, point.spectrum("Sx")):
    print(f"{w:5.2f}    {intensity:.9f}")
