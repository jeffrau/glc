"""Spin-half XX chain through eighth order in inverse temperature with J = 1."""
import glc

cfg = glc.load_example("xx_chain_high_temperature")
result = glc.run(cfg, order=8)
for name in result.series_names:
    if name.endswith("_per_site"):
        series = result.series(name)
        print(name, "known order", series.order, "coefficients", series.coefficients)
