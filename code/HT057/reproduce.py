"""Reeve and Betts, J. Phys. C 8, 2642 (1975). Spin-1/2 XY model with quenched site dilution.

    -βH = K Σ_<ij> (a†_i a_j + a_i a†_j) = 2K Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  Eq. (2.1),
where each site of the fcc, bcc or sc lattice is occupied with probability p.
Fluctuation Y of the transverse spin in powers of p at fixed K (Appendix 1), and the free energy
f = ln Z per site of the full lattice, p = 1, in powers of K (Appendix 2).
"""
import json
import glc

# Primitive vectors, Kc(1), the values of t = Kc(1)/K in Tables A1-A3, the largest cluster
# in sites and the order in K. The paper has clusters of seven sites on all three lattices, but
# for fcc these exceed GLC's default limit on the memory for listing clusters
# (max_support_workspace_bytes), so fcc stops at six.
lattices = {
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.495, [1, 0.8, 0.6, 0.4, 0.2], 7, 6),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 0.344, [1, 0.8, 0.6, 0.4, 0.2], 7, 6),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 0.221,
            [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], 6, 7),
}
data = {}
for name, (vectors, Kc, temperatures, sites, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

    # Expansion in connected clusters of sites. A cluster of n sites is occupied with probability pⁿ, so the
    # contribution of all n-site clusters is the coefficient of pⁿ. There are over 100,000 clusters.
    # max_clusters adds a count limit to the workspace budget.
    calc = glc.nlce(model, order=sites, betas=[Kc/t for t in temperatures], symmetry=True,
                    limits={"max_clusters": 2_000_000})
    calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])}, momenta=[[0, 0, 0]])
    Y = calc.run(threads=8).variance("2Sx")

    calc = glc.high_temperature(model, order=order, symmetry=True, arithmetic="rational")
    f = calc.run(threads=8).log_partition()

    data[name] = {"t": temperatures, "Y": Y.increments, "f": f.coefficients_text}

with open("result.json", "w") as file:
    json.dump(data, file)
