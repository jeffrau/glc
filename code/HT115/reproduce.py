"""Spin-one correlation moments on an infinite chain, Tables I–III."""
import json
import glc

data = {}
for label, axis, order in [("XXXz","z",18), ("XXz","z",22), ("XXx","x",22)]:
    model = glc.model()
    a = model.add_spin(1)
    model.add_exchange(a, a, [1], 1 if label=="XXXz" else [[1,0,0],[0,1,0],[0,0,0]])
    calc = glc.frequency_moments(model, order=order, arithmetic="quad" if order==22 else None,
                                 limits=dict(max_support_workspace_bytes=32 * 1024**3))
    calc.add_observable(axis, glc.spin(axis))
    r = calc.run(threads=1)
    if order == 18:
        data[label] = {j: r.frequency_correlation(axis, delta=[j]).real for j in range(10)}
    else:
        rows = r.to_decimal_dict()["frequency_moments"]["covariance"]
        data[label] = {row["delta"][0]: [str(x) for x,y in row["coefficients"]] for row in rows}

with open("result.json", "w") as f:
    json.dump(data, f)
