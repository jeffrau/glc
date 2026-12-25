"""Elliott and Wood, J. Phys. C 4, 2359 (1971), Table 1. Ising model in a transverse field.

Eq. (1) for nearest neighbours of the square and simple cubic lattices, with spin ½,
    H = -Γ Σ_i Sˣ_i - J Σ_<ij> Sᶻ_i Sᶻ_j.
Table 1 has the susceptibility χ_zz as a series in βJ at eight fixed values of u = βΓ/2.
Here β = 1, and the susceptibility of σᶻ = 2Sᶻ is calculated for a set of small J at each u.
compare.py extracts the powers of J. In the table J stands for the J of Eq. (1) divided by 4,
as explained there.
"""
import json
import numpy as np
import glc

# Chebyshev points between -0.14 and 0.14.
couplings = 0.14*np.polynomial.chebyshev.chebpts1(20)

data = {}
for d in (2, 3):  # square and simple cubic
    cell = glc.unit_cell(*np.eye(d))
    cell.add_site([0]*d)
    for u in (0, 0.1, 0.7, 1.3, 1.9, 2.5, 3.1, 5):
        chi = []
        for j in couplings:
            model = glc.model(cell, spin=0.5, field=[2*u, 0, 0])
            model.add_exchange(glc.neighbours(cell), np.diag([0, 0, -4*j]))
            # A cluster of m sites first contributes at order J^(m-1), so clusters of up to
            # six sites are exact through J⁵, the last power in the table.
            calc = glc.nlce(model, order=6, temperatures=[1])
            calc.add_observable("σz", glc.spin([0, 0, 2]))
            chi.append(calc.run().susceptibility("σz").at_order(6)[0])
        data[f"{d},{u}"] = np.real(chi).tolist()

with open("result.json", "w") as f:
    json.dump({"J/4": couplings.tolist(), "chi": data}, f)
