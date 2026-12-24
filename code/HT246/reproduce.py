"""Sawtooth Heisenberg chain. J1 runs along the base and J2 on the zigzag."""
import json
import glc

results = {}
# Use both axes, the symmetric point and twelve signed ratios.
for j1, j2 in [(2, 0), (0, 1), (1, 1)] + [(1, j) for j in range(-7, 7) if j not in (0, 1)]:
    m = glc.model(glc.unit_cell([1, 0, 0], [0, 2, 0], [0, 0, 3], dimension=1))
    a = m.add_spin(0.5, [0])
    b = m.add_spin(0.5, [0.5])
    if j1:
        m.add_exchange(a, a, [1], j1)
    if j2:
        m.add_exchange(a, b, [0], j2)
        m.add_exchange(b, a, [1], j2)
    # The susceptibility through β¹³ requires the thermal series through β¹⁴.
    calc = glc.high_temperature(m, order=14, symmetry=True, arithmetic="rational",
                                limits={"max_clusters": 1500000, "thermal_bridge_responses": True})
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=4)
    results[f"{j1},{j2}"] = {"d": r.heat_capacity().coefficients_text,
                            "c": r.susceptibility("z").coefficients_text}

with open("result.json", "w") as f:
    json.dump(results, f, allow_nan=False)
