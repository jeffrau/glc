"""Viswanathan, J. Stat. Mech. (2021) 073104, arXiv:2104.03430, Eqs. (58) and (59).

Ising model on the square lattice with coupling J1 along one axis and J2 along the other,
    H = -J1 Σ_<ij>1 σ_i σ_j - J2 Σ_<ij>2 σ_i σ_j,  σ = ±1,  K1 = J1/kT,  K2 = J2/kT.
High-temperature series for ln Z per site.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
site = cell.add_site([0, 0])

def ln_Z(J2, order, **options):
    """Series in K1 with J1 = 1."""
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(site, site, [1, 0], -1)
    if J2:
        model.add_exchange(site, site, [0, 1], -J2)
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational", **options)
    return [str(c) for c in calc.run(threads=8).log_partition().coefficients]

# Eq. (58) goes to twelve bonds. At K1¹² the series is a polynomial in J2² of degree six,
# so seven values of J2 separate the powers of K1 and K2.
data = {"J2": {J2: ln_Z(J2, 12) for J2 in range(7)}}

# Eq. (59), with J1 = J2, goes to 30 bonds. Order 24 needs more than the default limit of
# 100,000 graphs.
data["isotropic"] = ln_Z(1, 24, limits={"max_clusters": 6_500_000})

with open("result.json", "w") as f:
    json.dump(data, f)
