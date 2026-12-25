"""Collins, Phys. Rev. B 2, 4552 (1970), Tables I–III. Range of spin correlations.

    H = -2J Σ_<ij> S_i·S_j,  nearest neighbours on the cubic lattices, spins 1/2 to 3.
High-temperature series in J/kT, to fourth order, for two squared ranges ξ²,
    χ(k) = χ(k0) [1 - ξ_χ² q² + ...]  from the static susceptibility,
    S(k) = S(k0) [1 - ξ_S² q² + ...]  from the equal-time correlations, with q = k - k0.
The peak k0 is 0 for a ferromagnet and the wavevector τ of the two-sublattice order for an
antiferromagnet. The fcc lattice has no such order. The unit of length is the cubic lattice constant.
"""
import json
from itertools import product
import glc

cells = {
    "sc": glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc": glc.unit_cell([-1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [1/2, 1/2, -1/2]),
    "fcc": glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]),
}
# All cell translations that four bonds can reach.
translations = list(product(range(-4, 5), repeat=3))

data = []
for lattice, cell in cells.items():
    cell.add_site([0, 0, 0])
    # τ in units of the primitive reciprocal vectors. It gives the phase (-1)^(n1+n2+n3).
    peaks = {"0": [0, 0, 0]} if lattice == "fcc" else {"0": [0, 0, 0], "tau": [1/2, 1/2, 1/2]}
    for S in (0.5, 1, 1.5, 2, 2.5, 3):
        model = glc.model(cell, spin=S)
        model.add_exchange(glc.neighbours(cell), -2)  # J = 1

        # The order counts two powers of β that belong to the field: 6 gives Tχ through β⁴.
        calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs")
        calc.add_expectation("Sz", glc.spin("z"))
        calc.add_susceptibility("Sz", spatial=True)
        result = calc.run()
        chi = {n: glc.Series(c.real for c in result.susceptibility_at("Sz", delta=n).coefficients[1:])
               for n in translations}

        calc = glc.high_temperature(model, order=4, algorithm="abstract_graphs")
        calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=list(peaks.values()))
        equal_time = calc.run()

        for k0, momentum in peaks.items():
            # ξ² = Σ_n x² χ(n) / 2 Σ_n χ(n), for a wavevector along x.
            phase = {n: (-1)**sum(n) if k0 == "tau" else 1 for n in translations}
            total = sum(phase[n]*chi[n] for n in translations)
            second = sum(phase[n]*cell.cartesian(n)[0]**2*chi[n] for n in translations)
            range_S = equal_time.correlation_length_squared("Sz", momentum=momentum, direction=[1, 0, 0])
            data.append({"lattice": lattice, "S": S, "k0": k0,
                         "chi": (second/total/2).coefficients, "S(k)": range_S.coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
