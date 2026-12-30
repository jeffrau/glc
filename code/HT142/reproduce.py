"""Orain et al., Phys. Rev. Lett. 118, 237203 (2017). Breathing kagome lattice, DQVOF.

    H = J_△ Σ_△ S_i·S_j + J_▽ Σ_▽ S_i·S_j - h Σ_i Sᶻ_i,  S = 1/2, h = gμ_B H,
with J_△ on the triangles that point up and J_▽ on those that point down.
Series in β for log Z per spin through β¹² and h⁴, the orders used in the paper.

Some fits in the paper have exchanges such as 73 K and 37 K, whose 12th powers are too large for
GLC's exact integers. But the coefficient of βⁿhᵐ is a polynomial of degree n - m in J_△ and J_▽
that does not change if they are swapped, so seven ratios J_△/J_▽ determine it for all fits.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [1/2, 3**0.5/2], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)

data = {}
for J_up, J_down in [(1, 1), (1, 0), (2, 1), (3, 1), (3, 2), (4, 1), (4, 3)]:
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        # The three sites of a cell form a triangle △. The bonds between cells form the triangles ▽.
        J = J_down if any(bond.shift) else J_up
        if J:
            model.add_exchange(bond, J)
    # order counts β from the field too, so the term in h² has J through the power 10. There are over
    # 100,000 graphs. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=12, field_order=4, arithmetic="rational",
                                algorithm="abstract_graphs", limits={"max_clusters": 5_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    # log Z and its second and fourth derivatives with respect to h, at h = 0.
    data[f"{J_up},{J_down}"] = [result.series("log_partition_per_site").coefficients_text,
                                result.field_derivative("Sz", 2).coefficients_text,
                                result.field_derivative("Sz", 4).coefficients_text]

with open("result.json", "w") as f:
    json.dump(data, f)
