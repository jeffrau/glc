"""Spin-one square lattice with a T² low-temperature heat capacity and zero residual entropy."""
import glc

cfg = glc.load_example("heisenberg_square_spin_one")
cfg.pop("observable", None)
cfg["limits"].update(max_states=59049, threads=2)
result = glc.run(cfg, order=8)
logz = result.log_partition()
e0 = -2.32924  # Independent CCM estimate from Li and Bishop (2012), Table 3.
print("Actual logZ/entropy order:", logz.order, "e0:", e0, "alpha:", 2)
for method in ["original", "fractional"]:
    for m in range(logz.order // 2 - 1, logz.order // 2 + 2):
        n = logz.order - m
        try:
            fit = glc.entropy_pade(logz, e0, 2, n, m, regularization=method)
            point = fit.evaluate_energy(e0/2)
            print(method, f"[{n}/{m}]", "local sample T,C,s:", point.temperature,
                  point.heat_capacity, point.entropy)
        except (ValueError, RuntimeError) as error:
            print(method, f"[{n}/{m}] rejected:", error)
