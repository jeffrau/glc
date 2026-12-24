"""Direct moments for Sec. II of McFadden and Tahir-Kheli."""
import json
import glc

data = {}
for spin in (0.5, 1, 1.5):
    for g, h, t in [(1, 0, 0), (0.5, 0, 0), (1, 0.5, 0.5), (0.5, -1, 0.25), (0, 0.5, 1)]:
        model = glc.model()
        model.add_spin(spin)
        for shell, x, z in [(1, g, 1), (2, t, h)]:
            model.add_exchange(
                glc.neighbours(model.cell, shell=shell),
                [[-2 * x, 0, 0], [0, -2 * x, 0], [0, 0, -2 * z]],
            )
        calc = glc.frequency_moments(model, order=4)
        for k in "xz":
            calc.add_observable(k, glc.spin(k))
        result = calc.run(threads=1)
        for i in range(5):
            for k in "xz":
                v = result.frequency_moments(k, momentum=[i / 8])
                data[f"{spin},{g},{h},{t},{i},{k}"] = [2 * x for x in v.real[::2]]  # Eq. (2.11)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
