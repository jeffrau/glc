"""Spin-one square-lattice Heisenberg antiferromagnet.

See examples/native/heisenberg_square_spin_one.json.
"""
import glc

config = glc.load_example("heisenberg_square_spin_one")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", result.heat_capacity()(beta))
