"""Oitmaa and Zheng, J. Phys.: Condens. Matter 16, 8653 (2004), Tables 1-3.

    H = -J Σ_<ij> S_i·S_j - h Σ_i Sᶻ_i - h_s Σ_i η_i Sᶻ_i,  |J| = 1,
on the simple cubic (sc) and body-centred cubic (bcc) lattices, with η_i = 1 on one
sublattice and -1 on the other. Series in β for the susceptibility per spin that diverges at
the transition: uniform for the ferromagnet (J > 0), staggered for the antiferromagnet (J < 0).
"""
import json
import glc

# Two sites per cell, one on each sublattice.
lattices = {
    "sc": ([[1, 1, 0], [1, -1, 0], [1, 0, 1]], [1, 0, 0]),
    "bcc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1/2, 1/2, 1/2]),
}
# Orders for the uniform and the staggered field, for each lattice and 2S. The susceptibility
# is one order lower. The tables go to β¹⁵ for S = 1/2, to β¹³ (uniform) and β¹² (staggered)
# for S = 1 and to β¹⁰ for S = 3/2.
orders = {("sc", 1): (11, 10), ("sc", 2): (10, 10), ("sc", 3): (9, 9),
          ("bcc", 1): (10, 10), ("bcc", 2): (9, 9), ("bcc", 3): (8, 8)}

data = {}
for (lattice, twice_S), (uniform, staggered) in orders.items():
    vectors, second_site = lattices[lattice]
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    cell.add_site(second_site)
    for field, J, eta, order in [("uniform", 1, [1, 1], uniform),
                                 ("staggered", -1, [1, -1], staggered)]:
        model = glc.model(cell, spin=twice_S/2)
        model.add_exchange(glc.neighbours(cell), -J)
        # The largest runs need over 100,000 clusters and over 8 GiB of local workspace.
        limits = {"max_clusters": 12_000_000, "max_local_workspace_bytes": 16 * 2**30}
        calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits)
        calc.add_observable("Sz", glc.spin("z", weights=eta))
        result = calc.run(threads=2)
        data[f"{lattice}_{twice_S}_{field}"] = result.susceptibility("Sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
