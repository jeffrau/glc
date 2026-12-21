"""Spin-1/2 Kitaev honeycomb in a [111] field. Pair weight for Sz."""

import glc

cfg = glc.load_example("kitaev_111")
cfg["expansion"].update(two_particle=True, order=4, evaluate_at=.2)
cfg["symmetry"]["enabled"] = False
cfg["dynamics"] = {"probes": [
    dict(kind="spin", name="Sz", direction=[0, 0, 1]),
    dict(kind="spin", name="Sz_A", direction=[0, 0, 1], weights=[1, 0]),
]}
cfg["observable"] = cfg["dynamics"]["probes"][1]
result = glc.run(cfg, threads=1)
pair = result["two_particle"]
print("Pair workers", pair["workers"], "finite solves", pair["kernel_batching"]["evaluated_kernels"])
print("Integrated pair-weight series for Sz per spin, order", result.order)
for i, name in enumerate(("Gamma", "M", "K")):
    print(name, result.series(f"two_particle_weight_q{i}_probe0").coefficients)
