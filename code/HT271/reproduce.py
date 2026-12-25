"""Honecker and Läuchli, Phys. Rev. B 63, 174407 (2001). Frustrated trimer chain of spins 1/2.

Eq. (1.1) at h = 0, with a, b, c = S_{3i+1}, S_{3i+2}, S_{3i+3} the three spins of cell i:
    H = Σ_i [ J1 (c_{i-1}·a_i + a_i·b_i) + J2 b_i·c_i + J3 (a_i·c_i + b_i·a_{i+1}) ].
High-temperature series for the susceptibility χ of Sᶻ and the heat capacity c_v, per spin. The
paper prints them through fourth order in the exchanges, Eqs. (2.2) and (2.3), and plots χ at
twelfth order in Fig. 2.
"""
import json
import glc

def series(J1, J2, J3, order):
    """Coefficients of χ and c_v/k_B in powers of β, through `order` powers of the exchanges."""
    cell = glc.unit_cell([1])
    a, b, c = [cell.add_site([x]) for x in (0, 0.35, 0.65)]  # Only the bonds matter.
    model = glc.model(cell, spin=0.5)
    model.add_exchange(b, c, [0], J2)
    model.add_exchange(a, b, [0], J1)
    model.add_exchange(a, c, [-1], J1)
    model.add_exchange(a, c, [0], J3)
    model.add_exchange(a, b, [-1], J3)
    # In GLC, order also counts two powers of β that belong to the field.
    # Twelfth order has about two million clusters, more than the default limit allows.
    calc = glc.high_temperature(model, order=order+2, arithmetic="rational", symmetry=True,
                                limits={"max_clusters": 2_100_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    return {"chi": [float(x) for x in result.susceptibility("Sz").coefficients],
            "C": [float(x) for x in result.heat_capacity().coefficients]}

# With J1 = 1, these 15 pairs fix every term J2^v J3^w with v + w ≤ 4.
data = {"grid": [{"J2": J2, "J3": J3, **series(1, J2, J3, order=4)}
                 for J2 in range(5) for J3 in range(5 - J2)]}

# Fig. 2: J1 = -300 K, J2 = 280 K and J3 = -60 K, in units of 20 K.
data["Fig. 2"] = series(-15, 14, -3, order=12)["chi"]

with open("result.json", "w") as f:
    json.dump(data, f)
