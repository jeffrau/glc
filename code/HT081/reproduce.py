"""Spin-½ BCC magnet, |J₁| = 1. Expand in inverse temperature."""
import json
import glc

cell = glc.unit_cell([-.5,.5,.5], [.5,-.5,.5], [.5,.5,-.5])
cell.add_site([0,0,0])
data = {}
for j1 in (-1, 1):
    for j2 in (0, 0.1, 0.2, 0.3, 0.5):
        m = glc.model(cell, spin=0.5)
        m.add_exchange(glc.neighbours(cell), j1)
        if j2:
            m.add_exchange(glc.neighbours(cell, shell=2), j2)
        s = data[f"bcc J1={j1} J2={j2}"] = {}

        if j2 != 0.5:  # Figs. 1–2. Two field insertions for β¹¹ susceptibility.
            c = glc.high_temperature(m, order=11 if j2 else 12, algorithm="abstract_graphs",
                                     limits={"max_clusters": 2_000_000})
            if not j2:
                c.add_observable("z", glc.spin("z"))
            r = c.run(threads=6)
            s["heat"] = r.heat_capacity().coefficients[:12]
            if not j2:
                s["chi"] = r.susceptibility("z").coefficients[:12]

        if j2 != 0.2:  # Fig. 3. Equal-time correlations through β⁹.
            c = glc.high_temperature(m, order=9, algorithm="abstract_graphs",
                                     limits={"max_clusters": 200_000})
            c.add_static_structure_factor({"z": glc.spin("z")})
            r = c.run(threads=6)
            s["zz"] = r.to_dict()["static_structure"]["covariance"]
            if not j2:
                q = [0,0,0] if j1 < 0 else [.5,.5,.5]
                s["peak"] = r.variance("z", momentum=q).coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
