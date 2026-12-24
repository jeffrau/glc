"""Longitudinal pair moments, Morita, Tables III and V–VIII."""
import glc, json

cells = {
    "chain": glc.unit_cell([1]),
    "square": glc.unit_cell([1,0], [0,1]),
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-1,1,1], [1,-1,1], [1,1,-1]),
}
data = {}
for name, cell in cells.items():
    cell.add_site([0] * {"chain":1, "square":2}.get(name, 3))
    for spin in (.5, 1, 1.5, 2):
        # The eighth moment is tabulated only for BCC at spin one half.
        order = 8 if (name, spin) == ("bcc", .5) else 6
        for z in ((0,.5,1,1.5,2) if order == 8 else (0,.5,1,1.5)):
            m = glc.model(cell, spin=spin)
            m.add_exchange(glc.neighbours(cell), [[-2,0,0],[0,-2,0],[0,0,-2*z]])
            c = glc.frequency_moments(m, order=order, arithmetic="quad")
            c.add_observable("z", glc.spin("z"))
            r = c.run(threads=1)
            data[f"{name},{spin},{z}"] = r["frequency_moments"]["covariance"]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
