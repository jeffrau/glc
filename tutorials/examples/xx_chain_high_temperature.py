"""Spin-half XX chain through eighth order in inverse temperature with J = 1."""
import glc

cfg = glc.load_example("xx_chain_high_temperature")
result = glc.run(cfg, order=8)

cv = result.heat_capacity()
for series in (result.energy, result.entropy(), cv, result.log_partition()):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)
