"""Square ordered TFIM: H=-sum SzSz-lambda sum Sx.

See examples/native/tfim_square_ordered.json.
"""
import glc

config = glc.load_example("tfim_square_ordered")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
print("e(lambda=0.2) =", result.energy(0.2))
