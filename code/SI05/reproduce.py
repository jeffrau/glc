"""Pan, Phys. Lett. A 374, 3225 (2010). Spin-1 antiferromagnet with easy-plane anisotropy on the
sc and bcc lattices.

    H = J Σ_<ij> S_i·S_j + D Σ_i (Sˣ_i)² - h_s (Σ_A Sᶻ_i - Σ_B Sᶻ_j),  Eq. (1).
Two results for the staggered susceptibility χ:

1. At zero temperature, the series in K = J/D of Eqs. (18) and (19). At J = 0 every spin is in
   the state with Sˣ = 0. The scripts name the axes differently: hard axis z, field along x.
2. At D = 0, the high-temperature series of χ/β. It gives the Néel temperature at the left end
   of the curves in Figs. 1 (sc) and 2 (bcc).
"""
import json
import glc

data = {"T = 0": {}, "D = 0": {}}

# 1. D = 1, so the coefficients are those of χD.
_, _, Sz = glc.spin_components()
for name, cell in [("sc", glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])),
                   ("bcc", glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]))]:
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=1)
    model.set_onsite(site, Sz**2)
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.local_product(model, order=6, symmetry=True)
    # This wavevector, in units of the reciprocal vectors, has opposite signs on neighbours.
    calc.add_static_response(glc.spin("x"), wavevector=[0.5, 0.5, 0.5])
    data["T = 0"][name] = calc.run().static_response().susceptibility.coefficients

# 2. The cell has one site on each sublattice.
for name, vectors in [("sc", ([0, 1, 1], [1, 0, 1], [1, 1, 0])),
                      ("bcc", ([1, 0, 0], [0, 1, 0], [0, 0, 1]))]:
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0, 0, 0])
    cell.add_site([0.5, 0.5, 0.5])
    model = glc.model(cell, spin=1)
    model.add_exchange(glc.neighbours(cell), 1)
    # The paper has χ/β through (βJ)⁶. compare.py also prints an estimate that uses (βJ)⁷. The order counts
    # two more powers of β that belong to the field. There are over 100,000 clusters. max_clusters adds a
    # count limit to the workspace budget.
    calc = glc.high_temperature(model, order=9, symmetry=True, limits={"max_clusters": 2_000_000})
    calc.add_observable("M", glc.spin("z", weights=[1, -1]))
    data["D = 0"][name] = calc.run(threads=8).susceptibility("M").coefficients[1:]

with open("result.json", "w") as f:
    json.dump(data, f)
