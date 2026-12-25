"""Kim and Joseph, J. Phys. A 8, 891 (1975), Eqs. (1)–(17) and the appendix.

Potts model with q colours, Eq. (1),
    -H/kT = K Σ_<ij> δ(σ_i, σ_j) + Σ_i ζ(σ_i),  K = J/kT,
where ζ(σ) is a field that depends on the colour. This gives the free energy in one such field
through K², and the second and third derivatives of ln Z with respect to ζ_1 at zero field.
"""
import json
from math import sqrt
import numpy as np
import glc

lattices = {"sq": ([1, 0], [0, 1]), "tri": ([1, 0], [1/2, sqrt(3)/2]),
            "sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
            "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
            "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0])}

def potts(lattice, q, colours):
    """Potts model without a field. The list colours has the colour of each state of a site."""
    vectors = lattices[lattice]
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    # The operator p_j is 1 for colour j, and δ(σ, σ') = Σ_j p_j p'_j.
    p = {f"p{j}": np.diag([int(colour == j) for colour in colours]) for j in range(q)}
    no_energy = np.zeros((len(colours), len(colours)))
    states = glc.local_space(no_energy, p, physical_spins=1)  # results per site
    model = glc.model(cell, sites={site: states})
    for name in p:
        model.add_product(glc.neighbours(cell), name, name, -1)
    return model, site

data = {}

# ln Z per site in a fixed field with exp(ζ_1) = 2, the others zero. Counting the first
# colour twice has the same effect.
for lattice in lattices:
    for q in (2, 3):
        model, site = potts(lattice, q, [0, *range(q)])
        result = glc.high_temperature(model, order=2).run()
        data[f"{lattice}{q}field"] = result.log_partition().coefficients

# Derivatives with respect to ζ_1 at zero field. The order includes the two or three powers of
# 1/kT that belong to the field, so 9 gives them through K⁷ and K⁶. The paper goes to K⁸.
orders = {("sq", 3): 9, ("sq", 4): 8, ("sq", 5): 6, ("sq", 6): 6,
          ("tri", 3): 8, ("tri", 4): 8, ("tri", 5): 6, ("tri", 6): 6, ("tri", 7): 5, ("tri", 8): 5,
          ("fcc", 3): 6}
for (lattice, q), order in orders.items():
    model, site = potts(lattice, q, range(q))
    # Some of these need more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=order, field_order=3, symmetry=True,
                                limits={"max_clusters": 5_500_000})
    calc.add_observable("n1", glc.operator(site, "p0"))
    result = calc.run(threads=8)
    data[f"{lattice}{q}"] = [result.field_derivative("n1", k).coefficients[k:] for k in (2, 3)]

with open("result.json", "w") as f:
    json.dump(data, f)
