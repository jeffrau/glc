"""Boundary spin of the XXZ chain at infinite temperature, J = 1."""
import json
import glc

data = {}
for delta, levels in [(1,12), (.5,11)]:
    model = glc.model()
    # Each commutator can extend the support by one bond from the free end.
    sites = [model.add_spin(.5) for _ in range(levels + 1)]
    for a, b in zip(sites, sites[1:]):
        model.add_exchange(a, b, [0], [[-1,0,0], [0,-1,0], [0,0,-delta]])
    calc = glc.frequency_moments(model, order=2*levels, arithmetic="quad")
    calc.add_observable("end", glc.spin("x", site=sites[0]))
    result = calc.run(threads=1)
    data[str(delta)] = result.to_decimal_dict()["frequency_moments"]["covariance"][0]["coefficients"]

with open("result.json", "w") as f:
    json.dump(data, f, default=str, allow_nan=False)
