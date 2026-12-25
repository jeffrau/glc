"""Rushbrooke, J. Math. Phys. 5, 1106 (1964). Randomly dilute Ising ferromagnet.

    H = -2J Σ_(ij) S_3(i) S_3(j) - gβH Σ_i S_3(i),  spin 1/2,
where the paper's β is the Bohr magneton.
Each site of the lattice is occupied with probability p. The free energy is a sum over connected
clusters of m sites, each with weight pᵐ. This needs the partition functions of the finite
clusters, which are calculated here for up to four sites, as series in K = J/2kT. The chain,
square, simple cubic and bcc lattices have no triangles, so five clusters are enough.
The same series for the full lattices, p = 1, serve as a test.
"""
import json
import glc

def series(model):
    """ln Q and the zero-field susceptibility per site, in powers of K."""
    # Order 5 gives kTχ through K⁴, since two powers of 1/kT belong to the field.
    calc = glc.high_temperature(model, order=5, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_observable("2S3", glc.spin([0, 0, 2]))
    result = calc.run()
    return {"ln Q": result.log_partition().coefficients_text,
            "chi": result.susceptibility("2S3").coefficients_text}

# In units of J/2, so that K is 1/T: -2J S_3 S_3 = -4 (J/2) S_3 S_3.
ising = [[0, 0, 0], [0, 0, 0], [0, 0, -4]]

# The clusters by their label in Table I, with the pairs of sites that are neighbours.
clusters = {
    "2":  [(0, 1)],
    "3a": [(0, 1), (1, 2)],
    "4a": [(0, 1), (1, 2), (2, 3)],
    "4b": [(0, 1), (0, 2), (0, 3)],
    "4d": [(0, 1), (1, 2), (2, 3), (3, 0)],
}
data = {"clusters": {}, "lattices": {}}
for name, pairs in clusters.items():
    cell = glc.unit_cell([1])
    sites = [cell.add_site([0]) for _ in range(int(name[0]))]
    model = glc.model(cell, spin=0.5)
    for i, j in pairs:
        model.add_exchange(sites[i], sites[j], [0], ising)  # [0]: both in the same cell
    data["clusters"][name] = series(model)

lattices = {
    "chain":  [[1]],
    "square": [[1, 0], [0, 1]],
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), ising)
    data["lattices"][name] = series(model)

with open("result.json", "w") as f:
    json.dump(data, f)
