"""Betts, Elliott and Lee, Can. J. Phys. 48, 1566 (1970). Spin-1/2 XY model on the cubic lattices.

Eq. [3.2] of the paper, with a†_i = S⁺_i, is
    H = -J Σ_<ij> (a†_i a_j + a_i a†_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  J = 1.
High-temperature series in K = J/kT for ln Z and the specific heat per spin, and for the
fluctuation Y of the transverse spin, on the fcc, bcc and sc lattices.
"""
import json
import glc

# Primitive vectors, and the order of Y. The paper has Y through K⁹ on all three.
lattices = {
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 9),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 8),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 7),
}
data = {}
for name, (vectors, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # Y is the variance of Σ_i 2Sˣ_i per spin, which is its second cumulant.
    # There are more than the default limit of 100,000 clusters, here and below.
    calc = glc.high_temperature(model, order=order, symmetry=True, limits={"max_clusters": 18_000_000})
    calc.add_cumulants({"2Sx": glc.spin([2, 0, 0])}, orders=[2])
    result = calc.run(threads=8)
    data[name] = {"Y": result.cumulant("2Sx", 2).coefficients}

    # The paper has no ln Z for the sc lattice. For bcc it goes to K¹⁰.
    if name == "bcc":
        data[name].update({"logZ": result.log_partition().coefficients,
                           "C": result.heat_capacity().coefficients})
    if name == "fcc":
        # Without Y the series can go to K¹⁰. The paper has K¹¹.
        calc = glc.high_temperature(model, order=10, symmetry=True, arithmetic="rational",
                                    limits={"max_clusters": 24_000_000})
        result = calc.run(threads=8)
        data[name].update({"logZ": result.log_partition().coefficients_text,
                           "C": result.heat_capacity().coefficients_text})

with open("result.json", "w") as f:
    json.dump(data, f)
