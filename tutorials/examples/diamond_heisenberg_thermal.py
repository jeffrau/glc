"""Spin-half diamond Heisenberg antiferromagnet.

See examples/native/diamond_heisenberg_thermal.json.
"""
import glc

config = glc.load_example("diamond_heisenberg_thermal")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", result.heat_capacity()(beta))
