"""Anisotropic rare-earth pyrochlore, Oitmaa et al. 2013 parameters (kelvin).

See examples/native/pyrochlore_anisotropic.json.
"""
import glc

config = glc.load_example("pyrochlore_anisotropic")
result = glc.run(config, order=4)
print(result)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition()):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

beta = 0.2  # inverse temperature in the input energy units
print("e(beta=0.2) =", result.energy(beta))
print("C/kB(beta=0.2) =", cv(beta))
