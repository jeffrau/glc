"""Richter, Lohmann, Schmidt and Johnston, J. Phys.: Conf. Ser. 529, 012023 (2014). J1-J2 magnet.

    H = J1 Σ_<ij> S_i·S_j + J2 Σ_[ij] S_i·S_j,  Eq. (1),
with nearest and next-nearest neighbours on the square lattice, J1 = ±1 and J2 ≥ 0.
High-temperature series for the uniform susceptibility, spins 1/2 and 1, through β¹⁰ (β = 1/T).
"""
import json
from fractions import Fraction
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

# The values of J2 in Figs. 1, 3 and 4, as strings to keep them exact.
couplings = {
    (0.5, -1): ["0.5", "0.55", "0.6", "0.65", "0.7", "0.75", "0.8", "0.9", "1", "1.1", "1.5"],
    (0.5, 1): ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.65", "0.7", "0.8", "0.9",
               "1", "1.1", "1.5"],
    (1, -1): ["1"],
    (1, 1): ["0", "1"],
}
data = []
for (S, J1), values in couplings.items():
    for J2 in values:
        model = glc.model(cell, spin=S)
        model.add_exchange(glc.neighbours(cell), J1)
        if J2 != "0":
            model.add_exchange(glc.neighbours(cell, shell=2), Fraction(J2))
        # The total Sᶻ is conserved, so Tχ is its variance and order 9 gives χ through β¹⁰.
        # Two different couplings need more clusters than the default limit of 100,000.
        calc = glc.high_temperature(model, order=9, algorithm="abstract_graphs",
                                    arithmetic="rational", limits={"max_clusters": 5_000_000})
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
        T_chi = calc.run(threads=8).variance("Sz").coefficients
        data.append({"S": S, "J1": J1, "J2": float(J2), "T chi": [float(c) for c in T_chi]})

with open("result.json", "w") as f:
    json.dump(data, f)
