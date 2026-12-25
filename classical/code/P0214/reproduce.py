"""Mo and Ferer, Phys. Rev. B 43, 10890 (1991), Eq. (A1) and Tables I-III.

Axial next-nearest-neighbour Ising (ANNNI) model on the fcc lattice, with K1 = K and K2 = ΔK,
    βH = -K Σ_<ij> σ_i σ_j + ΔK Σ_[ij] σ_i σ_j,  σ = ±1.
The axis is [-1,1,1], and the planes perpendicular to it are triangular lattices. <ij> are all
nearest neighbours, six in the plane and three in each adjacent plane, and [ij] are pairs two
planes apart, three on each side. The paper calls K ferromagnetic and ΔK antiferromagnetic, as
here, although Eq. (1.1) has the opposite overall sign.

High-temperature series in K for ln Z per site and for the correlations <σ_0 σ_r>, summed over
each plane. The coefficient of Kⁿ is a polynomial of degree n in Δ, found from Δ = 0, 1, ..., 7.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
# [-1,1,2], [-1,2,1] and [-2,1,1], each the sum of two of the steps [0,1,1], [-1,1,0]
# and [-1,0,1] to the next plane. The first number counts planes.
two_planes = [[2, 0, -1], [2, -1, 0], [2, -1, -1]]

data = {"ln Z": [], "planes": []}
for Delta in range(8):
    # ln Z through K⁷.
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    if Delta > 0:
        for r in two_planes:
            model.add_exchange(site, site, r, Delta)
    calc = ex.renormalized_high_temperature(model, order=7, arithmetic="rational")
    data["ln Z"].append([str(c) for c in calc.run(threads=8).log_partition().coefficients])

    # Correlations through K⁶. The paper goes to K¹².
    model = glc.model(cell, spin=1/2)
    # σ = 2Sᶻ, so that σ_i σ_j = 4 Sᶻ_i Sᶻ_j.
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    if Delta > 0:
        for r in two_planes:
            model.add_exchange(site, site, r, [[0, 0, 0], [0, 0, 0], [0, 0, 4*Delta]])
    calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor({"σ": glc.spin([0, 0, 2])})
    planes = {}
    for (plane, _, _), series in calc.run(threads=8).connected_correlations("σ", "σ").items():
        planes[plane] = [a + b for a, b in zip(series, planes.get(plane, [0]*7))]
    data["planes"].append([[plane, [str(c) for c in series]] for plane, series in planes.items()])

with open("result.json", "w") as f:
    json.dump(data, f)
