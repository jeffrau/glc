"""Rae, J. Phys. A 8, 347 (1975). Correlations of the classical anisotropic Heisenberg chain.

Unit vectors (x, y, z) on an infinite chain, Eq. (1),
    H = -Σ_j (a x_j x_{j+1} + b y_j y_{j+1} + c z_j z_{j+1}),  ν = 1/kT.
High-temperature series in ν for the pair correlations at distances r = 0 to 4,
the susceptibilities and the energy. The paper's formulas hold for all a, b, c and r.
"""
import json
import glc

couplings = {"xyz": (3, -2, 1), "mixed": (-4, 3, 2)}  # a, b, c

data = {}
for name, (a, b, c) in couplings.items():
    cell = glc.unit_cell([1])
    site = cell.add_site([0])
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(site, site, [1], [[-a, 0, 0], [0, -b, 0], [0, 0, -c]])
    # Pairs at a distance of two to four sites do not interact. Listing them with zero
    # coupling lets us measure their correlation.
    for r in (2, 3, 4):
        model.add_exchange(site, site, [r], 0)

    series = {}
    for i, axis in enumerate("xyz"):
        calc = glc.high_temperature(model, order=5, arithmetic="rational")
        calc.add_observable("spin", glc.spin(axis))
        result = calc.run()
        series["chi" + axis] = result.susceptibility("spin").coefficients_text  # through ν⁴
        series["energy"] = result.energy.coefficients_text

        # The formulas give the terms νʳ and νʳ⁺² at distance r.
        # The order counts one more power of ν for the measured product.
        only_axis = [[int(j == k == i) for k in range(3)] for j in range(3)]
        for r in range(5):
            if r == 0:
                product = glc.onsite([glc.spin_components()[i]**2])
            else:
                product = glc.bond_operator(cell.bond(site, site, [r]), only_axis)
            calc = glc.high_temperature(model, order=r+3, arithmetic="rational")
            calc.add_observable("product", product)
            series[f"{axis}{r}"] = calc.run().expectation("product").coefficients_text
    data[name] = series

with open("result.json", "w") as f:
    json.dump(data, f)
