"""Oitmaa, Hamer and Zheng, Phys. Rev. B 45, 9834 (1992), Tables I-IV.

Heisenberg antiferromagnet, Eq. (1), with spin 1/2 and 1 on the honeycomb lattice,
    H = Σ_<lm> [Sᶻ_l Sᶻ_m + x (Sˣ_l Sˣ_m + Sʸ_l Sʸ_m)],
and XY ferromagnet, Eq. (2), with spin 1/2 on the honeycomb and triangular lattices,
    H = -Σ_<lm> (Sˣ_l Sˣ_m + x Sʸ_l Sʸ_m).
The expansion in x starts from the Néel state along z for the first and from the ferromagnet
along x for the second. Energy, ordered moment, susceptibilities and energy gap of one magnon.
"""
import json
from math import sqrt
import glc

honeycomb = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
honeycomb.add_site([0, 0])
honeycomb.add_site([1/2, 1/(2*sqrt(3))])
triangular = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
triangular.add_site([0, 0])

def series(model, axes, moment, fields, order, field_order, gap_order):
    """Coefficients of xⁿ per site. `axes` are the directions of the unperturbed spins."""
    def expansion(n):
        # The highest orders have more than the default limit of 100,000 clusters.
        return glc.ising(model, axes=axes, order=n, algorithm="sites", symmetry=True,
                         limits={"max_clusters": 2_000_000})

    calc = expansion(order)
    calc.add_observable("M", moment)
    result = calc.run(threads=8)
    out = {"energy": result.energy.coefficients, "moment": result.expectation("M").coefficients}

    for name, spin in fields.items():
        calc = expansion(field_order)
        calc.add_static_response(spin)
        out[name] = calc.run(threads=8).static_response().susceptibility.coefficients

    # At k = 0 the honeycomb lattice has two magnons. The gap is the one that is lower for x > 0.
    calc = expansion(gap_order)
    calc.add_excitations()
    magnons = [branch.energy.coefficients for branch in calc.run(threads=8).branches([0, 0])]
    out["gap"] = min(magnons, key=lambda energy: energy[1])
    return out

# The paper has one more term in seven of the susceptibilities.
data = {}
staggered = glc.spin("z", weights=[1, -1])
for name, spin, order, field_order in [("half", 1/2, 14, 12), ("one", 1, 12, 10)]:
    model = glc.model(honeycomb, spin=spin)
    model.add_exchange(glc.neighbours(honeycomb), 1)
    data[name] = series(model, axes=[[0, 0, 1], [0, 0, -1]], moment=staggered,
                        fields={"parallel": staggered, "perpendicular": glc.spin("x")},
                        order=order, field_order=field_order, gap_order=10)

for name, cell, sites, order, field_order, gap_order in [("xy", honeycomb, 2, 14, 12, 10),
                                                         ("tri", triangular, 1, 11, 10, 9)]:
    model = glc.model(cell, spin=1/2)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, -1, 0], [0, 0, 0]])
    data[name] = series(model, axes=[[1, 0, 0]]*sites, moment=glc.spin("x"),
                        fields={"xx": glc.spin("x"), "yy": glc.spin("y"), "zz": glc.spin("z")},
                        order=order, field_order=field_order, gap_order=gap_order)

with open("result.json", "w") as f:
    json.dump(data, f)
