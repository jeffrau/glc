"""Moriya, Prog. Theor. Phys. 16, 23 (1956), Sec. 3B. Spin autocorrelation at high temperature.

    H = J Σ_<ij> S_i·S_j,  J = 1 (antiferromagnetic),  spins 1/2, 1 and 5/2,
with nearest neighbours on the simple cubic (NaCl type) and body-centred cubic (CsCl type)
lattices. The autocorrelation of one spin is expanded in time,
    <Sᶻ(t) Sᶻ> = <Sᶻ Sᶻ> - i t M_1 - (t²/2) M_2 + ...,
    M_1 = <Sᶻ [H, Sᶻ]>,  M_2 = <Sᶻ [H, [H, Sᶻ]]>,  with ħ = 1,
and M_1 and M_2 to second order in β = 1/kT.
"""
import json
import glc

cells = {
    "sc": glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "bcc": glc.unit_cell([-1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [1/2, 1/2, -1/2]),
}
data = {}
for lattice, cell in cells.items():
    cell.add_site([0, 0, 0])
    for S in (0.5, 1, 2.5):
        model = glc.model(cell, spin=S)
        model.add_exchange(glc.neighbours(cell), 1)
        calc = glc.high_temperature(model, order=2, algorithm="abstract_graphs")
        calc.add_frequency_moments({"Sz": glc.spin("z")}, powers=[1, 2])
        result = calc.run()
        # Both operators act on the same spin.
        moments = {f"M{k}": result.frequency_moment_at("Sz", k).coefficients for k in (1, 2)}
        data[f"{lattice},{S}"] = {name: [c.real for c in M] for name, M in moments.items()}

with open("result.json", "w") as f:
    json.dump(data, f)
