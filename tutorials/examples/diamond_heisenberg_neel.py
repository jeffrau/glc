"""Spin-half diamond J1-J2 Neel antiferromagnet, J2/J1=0.

See examples/native/diamond_heisenberg_neel.json.
"""
import glc

config = glc.load_example("diamond_heisenberg_neel")
result = glc.run(config, order=4)
print(result)
for name in result.series_names:
    series = result.series(name)
    if name.endswith("_per_site"):
        print(name, "known order", series.order, "coefficients", series.coefficients)
print("e(lambda=0.2) =", result.energy(0.2))
