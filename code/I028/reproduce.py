"""Oitmaa, Hamer and Zheng, Phys. Rev. B 50, 3877 (1994), Tables II-V.

Heisenberg antiferromagnet, Eq. (1), with spin 1/2 and 1 on the simple cubic (sc) and
body-centred cubic (bcc) lattices,
    H = Σ_<lm> [Sᶻ_l Sᶻ_m + x (Sˣ_l Sˣ_m + Sʸ_l Sʸ_m)],
and XY ferromagnet, Eq. (2), with spin 1/2 on these and the face-centred cubic (fcc) lattice,
    H = -Σ_<lm> (Sˣ_l Sˣ_m + x Sʸ_l Sʸ_m).
The expansion in x starts from the Néel state along z for the first and from the ferromagnet
along x for the second. Energy, ordered moment, susceptibilities and energy gap of one magnon.

In the antiferromagnet, turning every spin of one sublattice by π about x changes the sign of
Sʸ and Sᶻ there. The Néel state becomes a ferromagnet with one site per cell, a staggered
field along z becomes uniform, and a uniform field along x stays uniform.
"""
import json
import glc

lattices = {"sc": glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1]),
            "bcc": glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
            "fcc": glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])}
for cell in lattices.values():
    cell.add_site([0, 0, 0])

# Highest order for the energy and moment, the gap, and the susceptibilities along ("parallel")
# and across the ordered moments. For the XY model "transverse" is along y and "normal" along z.
orders = {
    ("sc", "half"): (10, 10, dict(parallel=10, transverse=9)),
    ("sc", "one"): (10, 10, dict(parallel=8, transverse=9)),
    ("bcc", "half"): (10, 10, dict(parallel=8, transverse=8)),
    ("bcc", "one"): (10, 10, dict(parallel=8, transverse=8)),
    ("sc", "xy"): (10, 9, dict(parallel=8, transverse=9, normal=9)),
    ("bcc", "xy"): (8, 8, dict(parallel=8, transverse=8, normal=8)),
    ("fcc", "xy"): (9, 7, dict(parallel=7, transverse=7, normal=7)),
}

data = {}
for (lattice, kind), (order, gap_order, field_orders) in orders.items():
    cell = lattices[lattice]
    model = glc.model(cell, spin=1 if kind == "one" else 1/2)
    if kind == "xy":
        J = [[-1, 0, 0], [0, -1, 0], [0, 0, 0]]
        directions = dict(parallel="x", transverse="y", normal="z")
        axes = [[1, 0, 0]]
    else:
        J = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
        directions = dict(parallel="z", transverse="x")
        axes = [[0, 0, 1]]
    model.add_exchange(glc.neighbours(cell), J)

    def expansion(n, algorithm="sites", symmetry=True):
        # The highest orders have more than 100,000 clusters.
        return glc.ising(model, axes=axes, order=n, algorithm=algorithm, symmetry=symmetry,
                         limits={"max_clusters": 2_000_000})

    calc = expansion(order)
    if lattice == "fcc" or (lattice == "bcc" and kind != "xy"):
        calc = expansion(order, algorithm="abstract_graphs", symmetry=False)
    calc.add_observable("M", glc.spin(directions["parallel"]))
    result = calc.run(threads=8)
    series = {"energy": result.energy, "moment": result.expectation("M")}

    for field, n in field_orders.items():
        calc = expansion(n)
        calc.add_static_response(glc.spin(directions[field]))
        series[field] = calc.run(threads=8).static_response().susceptibility

    if kind == "xy":
        calc = expansion(gap_order)
    elif lattice == "sc" and kind == "half":
        calc = glc.ising(model, axes=axes, order=gap_order, algorithm="sites",
                         symmetry=True, arithmetic="rational")
    else:
        calc = glc.ising(model, axes=axes, order=gap_order, symmetry=True)
        calc.add_observable("M", glc.spin("z"))
    calc.add_excitations()
    series["gap"] = calc.run(threads=8).band_series([0, 0, 0])  # at k = 0

    data[f"{lattice}_{kind}"] = {quantity: [float(x) for x in s.coefficients] for quantity, s in series.items()}

with open("result.json", "w") as f:
    json.dump(data, f)
