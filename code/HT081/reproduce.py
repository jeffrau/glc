"""Richter, Müller, Lohmann and Schmidt, Phys. Procedia 75, 813 (2015), Figs. 1-3.

Spin-1/2 J1-J2 model on the body-centred cubic lattice, Eq. (1),
    H = J1 Σ_<ij> S_i·S_j + J2 Σ_[ij] S_i·S_j,  J1 = ±1,
with first and second neighbours. High-temperature series per spin for the heat capacity and the
uniform susceptibility through β¹¹, and for the correlations <Sᶻ_0 Sᶻ_r> through β⁹.
"""
import json
import glc

# The primitive vectors of the paper. The cubic lattice constant is one.
cell = glc.unit_cell([-1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [1/2, 1/2, -1/2])
cell.add_site([0, 0, 0])

data = {}
for J1 in [-1, 1]:
    for J2 in [0, 0.1, 0.2, 0.3, 0.5]:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), J1)
        if J2:
            model.add_exchange(glc.neighbours(cell, shell=2), J2)
        data[f"bcc J1={J1} J2={J2}"] = series = {}

        # Figures 1 and 2 have J2 up to 0.3. The order of the susceptibility counts two powers of β
        # that belong to the field, so 12 gives it through β¹¹. It is computed for J2 = 0 only,
        # because with J2 that order has ten million graphs. The lower orders with J2 also have
        # more graphs than the default limit of 100,000, here and below.
        if J2 <= 0.3:
            calc = glc.high_temperature(model, order=11 if J2 else 12, algorithm="abstract_graphs",
                                        limits={"max_clusters": 2_000_000})
            if J2 == 0:
                calc.add_observable("Sz", glc.spin("z"))
            result = calc.run(threads=8)
            series["C"] = result.heat_capacity().coefficients[:12]  # through β¹¹
            if J2 == 0:
                series["chi"] = result.susceptibility("Sz").coefficients

        # Figure 3 leaves out J2 = 0.2.
        if J2 != 0.2:
            calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs",
                                        limits={"max_clusters": 200_000})
            calc.add_static_structure_factor({"Sz": glc.spin("z")})
            pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
            # r is given by its three integer components along the primitive vectors.
            series["SzSz"] = [[r, [c.real for c in values]] for r, values in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
