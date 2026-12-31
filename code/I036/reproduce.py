"""Zheng and Oitmaa, Phys. Rev. B 67, 224421 (2003). Ferrimagnet with spins 1/2 and 1.

    H = J Σ_<ij> [sᶻ_i Sᶻ_j + (x/2)(s⁺_i S⁻_j + s⁻_i S⁺_j)],  Eq. (1),
with J = 1, spins 1/2 (s) and 1 (S) on the two sublattices of the chain, the square lattice
and the simple cubic lattice, expanded in x about the Néel state.

Energy per spin and moment M1 of the spin-1/2 sites, to the paper's order. Energies of the two
magnon branches at k = 0, for the chain to order 22. For the square
lattice also the hopping amplitudes, which give the whole dispersion.
"""
import json
import glc

# Unit cell, position of the spin 1 (spin 1/2 is at the origin), and highest order for the
# energy and M1, and for the magnons.
lattices = {
    "chain": (glc.unit_cell([1]), [1/2], 22, 22),
    "square": (glc.unit_cell([1, 1], [1, -1]), [1, 0], 14, 10),
    "sc": (glc.unit_cell([1, 1, 0], [1, -1, 0], [1, 0, 1]), [1, 0, 0], 12, 8),
}
data = {}
for lattice, (cell, position, order, magnon_order) in lattices.items():
    a = cell.add_site([0]*len(position))
    b = cell.add_site(position)
    model = glc.model(cell, spin={a: 1/2, b: 1})
    model.add_exchange(glc.neighbours(cell), 1)
    threads = 1 if lattice == "chain" else 8

    def expansion(order, **limits):
        # There can be more than 100,000 clusters.
        return glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=order, algorithm="sites",
                         symmetry=True, limits={"max_clusters": 12_000_000, **limits})

    calc = expansion(order)
    # Expectation values are averages over all spins, half of which are spins 1/2.
    calc.add_observable("M1", glc.spin("z", weights=[2, 0]))
    result = calc.run(threads=threads)
    row = {"energy": result.energy.coefficients, "M1": result.expectation("M1").coefficients}

    # On the chain a uniform field splits unrelated total-Sz sectors.
    # It shifts each sector by a constant, leaving its eigenvectors unchanged.
    h = -1/8 if lattice == "chain" else 0
    if h:
        model = glc.model(cell, spin={a: 1/2, b: 1}, field=[0, 0, h])
        model.add_exchange(glc.neighbours(cell), 1)
        calc = glc.ising(model, axes=[[0,0,1], [0,0,-1]], order=magnon_order,
                         algorithm="sites", symmetry=True, limits={
                             "max_support_workspace_bytes": 56 << 30,
                             "max_local_workspace_bytes": 512 << 20,
                             "kernel_cache_bytes": 256 << 20})
        threads = 2
    else:
        calc = expansion(magnon_order, max_support_workspace_bytes=64 << 30)
    calc.add_excitations()
    result = calc.run(threads=threads)
    branches = result.band_branches([[0]*len(position)])[0]["branches"]  # at k = 0
    row["omega-"], row["omega+"] = [list(band["energy"]) for band in branches]
    row["omega-"][0] += h  # ΔSz = +1
    row["omega+"][0] -= h  # ΔSz = −1
    if lattice == "square":
        # Hopping within each sublattice, by displacement. Cell (m, n) is at (m+n, m-n).
        for name, site in [("minus", 1), ("plus", 0)]:
            row[name] = [[[m + n, m - n], [c.real for c in series]]
                         for (i, j, (m, n, _)), series in result.hopping.items() if i == j == site]
    data["ferri_" + lattice] = row

with open("result.json", "w") as f:
    json.dump(data, f)
