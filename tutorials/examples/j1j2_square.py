"""Frustrated square-lattice J1-J2 antiferromagnet, J1=1 J2=1/2.

See examples/native/j1j2_square.json.
"""
import glc

config = glc.load_example("j1j2_square")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", result.heat_capacity()(beta))
