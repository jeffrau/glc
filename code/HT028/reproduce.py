"""Bernu, Pierre, Essafi and Messio, Phys. Rev. B 101, 140403(R) (2020). Kagome antiferromagnet.

    H = J1 Σ_<ij> S_i·S_j - h Σ_i Sᶻ_i,  spin 1/2, J1 = 1, Eq. (1).
High-temperature series for ln Z per spin in β, with coefficients that are polynomials
in h², Eq. (3).
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2], coordinates="fractional")
for r in [[0, 0], [1/2, 0], [0, 1/2]]:
    cell.add_site(r)
bonds = glc.neighbours(cell)

def derivatives(J1, h, operator, highest, order):
    """Derivatives of ln Z with respect to s at s = 0, for H - s·operator. Each is a series in β."""
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    model.add_exchange(bonds, J1)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=order, field_order=highest, symmetry=True,
                                arithmetic="rational", limits={"max_clusters": 12_000_000})
    calc.add_observable("operator", operator)
    result = calc.run(threads=8)
    return [result.log_partition().coefficients_text,
            *[result.field_derivative("operator", k).coefficients_text for k in range(1, highest+1)]]

data = {
    # Low powers of the field, from derivatives with respect to h at h = 0.
    "h²": derivatives(1, 0, glc.spin("z"), 2, order=13),
    "h⁴": derivatives(1, 0, glc.spin("z"), 4, order=12),
    # High powers of the field. The coefficient of βⁿ has degree n in J1 and h together, so the
    # term with hᵐ has J1ⁿ⁻ᵐ. Seven derivatives with respect to J1 at J1 = 0 and h = 1 give
    # every term with n - m ≤ 7.
    "J1⁷": derivatives(0, 1, glc.bond_operator(bonds, -1), 7, order=16),
}
with open("result.json", "w") as f:
    json.dump(data, f)
