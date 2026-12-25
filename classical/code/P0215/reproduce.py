"""Butera and Pernici, Phys. Rev. B 83, 054433 (2011), Eqs. (3) and (4).

Ising model with spin s in a magnetic field on the simple cubic and bcc lattices, Eq. (1),
    H = -(J/s²) Σ_<ij> s_i s_j - (mH/s) Σ_i s_i,  s_i = -s, ..., s.
High-temperature series for ln Z per site in K = J/kT and h = mH/kT. The paper prints the
coefficient of K², a function f_2(h).
"""
import json
import glc

lattices = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]}
powers = {1: 4, 2: 8, 3: 6, 4: 6, 5: 4, 6: 4}  # 2s and the highest power of h

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    for twice_s, power in powers.items():
        # H = -Σ_<ij> Sᶻ_i Sᶻ_j - B Σ_i Sᶻ_i. The factors of s are put in by compare.py.
        model = glc.model(cell, spin=twice_s/2)
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])

        # The order counts the powers of 1/T from the exchange, two, and from the field.
        calc = glc.high_temperature(model, order=power+2, field_order=power,
                                    algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run(threads=2)  # Eight threads need more memory than GLC allows by default.

        # d^j(ln Z)/dBʲ at B = 0 for even j, at second order in the exchange.
        terms = [result.log_partition().coefficients[2]]
        for j in range(2, power+1, 2):
            terms.append(result.field_derivative("Sz", j).coefficients[j+2])
        data[f"{lattice}_{twice_s}"] = [str(c) for c in terms]

with open("result.json", "w") as f:
    json.dump(data, f)
