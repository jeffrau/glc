"""Inspect Padé fits to a thermal observable and a single-flavor gap series."""
import glc

thermal = glc.run(glc.load_example("heisenberg_square"), order=8)
heat_capacity = thermal.heat_capacity()
print("Heat capacity known beta order:", heat_capacity.order)
table = heat_capacity.pade_table(at=0.5, max_degree=4)
for fit in table["approximants"]:
    print(fit)  # Includes poles, conditioning and rejected fits.
print(table["comparison_note"])

config = glc.load_example("heisenberg_compass_square")
config.pop("observable", None)
result = glc.run(config, order=6)
gap = result.band_series([0, 0, 0])
print("Gamma gap lambda order:", gap.order)
print(gap.pade_table(at=1, max_degree=3))
# Dlog fits evaluate f'/f; IDAs integrate P f' + Q f = R.
analytic = glc.Series([1, 1, 1, 1, 1])  # Taylor expansion of 1/(1-x).
print("Dlog at x=0.2:", analytic.dlog_pade(0, 1).evaluate(0.2))
print("IDA at x=0.2:", analytic.differential_approximant(1, 0, 0).evaluate(0.2))
