"""Butera and Comi, Phys. Rev. B 65, 144431 (2002), and the tables in hep-lat/0204007 (its Ref. 62).

Ising model with spin S = 1/2, 1 and 3/2 on the simple cubic (sc) and bcc lattices, Eq. (1),
    H = -J Σ_<ij> s_i s_j,  s = Sᶻ/S,  Sᶻ = -S, ..., S.
The paper has J/2 in front of the sum. Its susceptibility 1 + 6β + ... on the sc lattice shows
that the sum counts each pair of neighbours twice. High-temperature series for the pair
correlations and for the fourth derivative of ln Z with respect to a field.
"""
import json
import glc
import glc.experimental as ex

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
# Highest orders. For the fourth derivative the order counts four powers of 1/T that belong
# to the field, so 18, 10 and 8 give it through β^14, β^6 and β^4. The paper goes to β^25
# for the correlations and β^23 for the fourth derivative.
fourth_order = {1/2: 18, 1: 10, 3/2: 8}

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    bonds = glc.neighbours(cell)
    signs = glc.model(cell, spin=glc.classical_ising())  # s = ±1, the case S = 1/2
    signs.add_exchange(bonds, -1)

    for S in (1/2, 1, 3/2):
        # <Sᶻ_0 Sᶻ_r> for every r, through order 10, with -Sᶻ_i Sᶻ_j on each bond.
        model = glc.model(cell, spin=S)
        model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
        calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_static_structure_factor({"Sz": glc.spin("z")})
        pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")

        if S == 1/2:
            calc = ex.renormalized_high_temperature(signs, order=fourth_order[S], field_order=4,
                                                    arithmetic="rational")
        else:
            calc = glc.high_temperature(model, order=fourth_order[S], field_order=4,
                                        algorithm="abstract_graphs", arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        field = calc.run(threads=8)

        data[f"{lattice}{round(2*S)}"] = {
            "pairs": [[r, [str(c) for c in series]] for r, series in pairs.items()],
            "four": [str(c) for c in field.field_derivative("Sz", 4).coefficients[4:]]}

        # Two longer series for S = 1/2 on the sc lattice: the susceptibility from the same
        # calculation, and ln Z, which gives the nearest-neighbour correlation through β^21.
        # Order 22 has more graphs than the default limit of 100,000.
        if (lattice, S) == ("sc", 1/2):
            data["sc1"]["chi"] = [str(c) for c in field.field_derivative("Sz", 2).coefficients[2:]]
            calc = ex.renormalized_high_temperature(signs, order=22, arithmetic="rational",
                                                    limits={"max_clusters": 2_000_000})
            ln_Z = calc.run(threads=8).log_partition()
            data["sc1"]["ln Z"] = [str(c) for c in ln_Z.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
