"""Square ordered TFIM: H=-sum SzSz-lambda sum Sx.

See examples/native/tfim_square_ordered.json.
"""
import glc

config = glc.load_example("tfim_square_ordered")
config["observable"]["name"] = "Sz"
result = glc.run(config, order=4)
print(result)

for series in (result.energy, result.expectation("Sz")):
    print(series.name, "known order", series.order, "coefficients", series.coefficients)

print("e(lambda=0.2) =", result.energy(0.2))
