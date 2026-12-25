"""Sarkis et al., Phys. Rev. B 102, 134418 (2020), Figs. 2(c), 2(f) and 4(b). Yb2Ge2O7.

Pseudospin 1/2 on the pyrochlore lattice, Eq. (1), with exchange written in local axes,
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j) + J±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + Jz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] },  ζ = -γ*.
Numerical linked cluster expansion in tetrahedra for the heat capacity, summed through three
and four tetrahedra, the magnetic susceptibility, summed through three, and the equal-time
structure factor at 1.8 K, summed through four.
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

Jzz, Jpm, Jpp, Jzpm = 0.128, 0.138, 0.044, -0.188  # meV, Table I and Eq. (C1)
gxy, gzz = 4.20, 1.93  # g± and g_z, Sec. III A
k_B = 0.08617333262145  # meV/K

# Local axes of the four spins, in cubic coordinates.
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
x = np.array([[-2, 1, 1], [-2, -1, -1], [2, 1, -1], [2, -1, 1]]) / np.sqrt(6)
y = np.cross(z, x)

# γ_ij between the four spins of a tetrahedron.
w = np.exp(2j*np.pi/3)
gamma = [[0, 1, w, w*w], [1, 0, w*w, w], [w, w*w, 0, 1], [w*w, w, 1, 0]]

def exchange(gamma):
    """Matrix J with S_i·J·S_j equal to the exchange in H, divided by k_B."""
    c, s = gamma.real, gamma.imag
    return np.array([
        [2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
        [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
        [-2*Jzpm*c, -2*Jzpm*s, Jzz]]) / k_B

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
model = glc.model(cell, spin=0.5)
for i, spin in enumerate(spins):
    # The columns are the moments of Sˣ, Sʸ and Sᶻ along the cubic axes, in units of μ_B.
    model.set_g(spin, np.column_stack([gxy*x[i], gxy*y[i], gzz*z[i]]).tolist())

# Each tetrahedron as (spin, cell). One lies inside a cell and one joins four cells.
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]
for t in tetrahedra:
    for (i, a), (j, b) in combinations(t, 2):
        bond = cell.bond(spins[i], spins[j], np.subtract(b, a).tolist())
        model.add_exchange(bond, exchange(gamma[i][j]+0j).tolist())
units = glc.units([[spins[i].at(shift) for i, shift in t] for t in tetrahedra])

# Evaluate at the temperatures (K) read from the figure. compare.py subtracts from the
# susceptibility its value at the last of them, 18.81 K.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)} | {18.81081186333})

data = {"T": T}
for order in (3, 4):
    # Double precision is enough here, and faster for the 8192 states of 13 spins.
    calc = glc.nlce(model, expansion=units, order=order, temperatures=T, arithmetic="double")
    if order == 3:
        calc.add_observable("M", glc.moment([1, 0, 0]))
    result = calc.run(threads=8)
    data[f"heat_{order}"] = result.heat_capacity().at_order(order)
    if order == 3:
        # The response is the same along every direction in a cubic crystal.
        data["chi_3"] = result.susceptibility("M").at_order(3)

# Fig. 4(b). Equal-time correlations of the magnetic moments along the cubic axes. GLC finds the
# rotations of space and spin that relate the clusters.
calc = glc.nlce(model, expansion=units, order=4, temperatures=[1.8], arithmetic="double",
                symmetry={"action": "spin_space"})
calc.add_static_structure_factor({"x": glc.moment([1, 0, 0]), "y": glc.moment([0, 1, 0]),
                                  "z": glc.moment([0, 0, 1])})
result = calc.run(threads=8)

# The momenta Q = (h, h, l) of the authors' grid in units of 2π/a, with one row for each l.
with open("map-fig4b.json") as f:
    paper = json.load(f)
h, l = np.meshgrid(paper["spec"]["x"]["centres"], paper["spec"]["y"]["centres"])
Q = np.array([h, h, l])
# S_ab(Q) = Σ_j <M_a(0) M_b(r_j)> exp(iQ·r_j) per spin, with r_j in units of a.
primitive = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])/2
S = np.zeros((3, 3, *h.shape), complex)
probes = result["components"]
for increment in result["increments"]:
    for term in increment:
        if term["quantity"] == "covariance":
            a, b = probes[term["a"]], probes[term["b"]]
            r = (np.add(term["delta"], b["position"]) - a["position"]) @ primitive
            S["xyz".index(a["name"]), "xyz".index(b["name"])] += (
                complex(*term["values"][0])/len(spins) * np.exp(2j*np.pi*np.tensordot(r, Q, 1)))

# Neutrons see the moments perpendicular to Q. The direction of Q = 0 is undefined.
length = np.sqrt((Q**2).sum(axis=0))
q = np.divide(Q, length, out=np.full_like(Q, np.nan), where=length > 1e-9)
intensity = np.einsum("aaij->ij", S.real) - np.einsum("aij,abij,bij->ij", q, S.real, q)
# The authors' scale is arbitrary. Both maps are divided by their mean over the momenta
# where the colour can be read.
colour = np.array(paper["mask"])
data["mean"] = intensity[colour == ""].mean()  # μ_B² per Yb
mask = np.where(colour == "excluded", "missing", np.where(length > 1e-9, "", "undefined"))
data["maps"] = {"fig4b": {
    "spec": paper["spec"], "kind": "glc", "mask": mask.tolist(),
    "values": np.where(mask == "", intensity/data["mean"], None).tolist(),
    "method": "Fourier sum of the moment correlations from GLC, perpendicular to Q, without a form factor."}}

with open("result.json", "w") as f:
    json.dump(data, f)
