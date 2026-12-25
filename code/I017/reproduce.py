"""Oitmaa, Zheng and Tompsett, Phys. Rev. B 73, 172401 (2006), preprint Tables I and III.

Hard-core bosons on the triangular lattice, Eq. (1) with V = 1, at zero temperature,
    H = Σ_<ij> n_i n_j - t Σ_<ij> (a†_i a_j + h.c.).
With n = Sᶻ + 1/2 this is a spin model, Eq. (4),
    H = Σ_<ij> [Sᶻ_i Sᶻ_j - 2t (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] + 3 Σ_i Sᶻ_i + constant.
The last two terms are fixed by the filling. compare.py adds them to the energy.

1. Filling 2/3. Sublattices α and β are full and γ is empty. Expansion in t.
2. Filling 1/2. Alternate rows α and β are full and empty. Fixed t = 0.06. A field
   h = 0.25 favours this state. The hopping is multiplied by λ and the field by 1 - λ,
   Eqs. (11) and (12), and everything is expanded in λ.
Each gives the energy, an order parameter, a difference of nearest-neighbour
correlators and the connected structure factor at the ordering momentum k*.
"""
import json
from math import sqrt
import glc

zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
half_zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1/2]]
minus_half_zz = [[0, 0, 0], [0, 0, 0], [0, 0, -1/2]]

# 1. Filling 2/3, with three sites in the magnetic cell.
cell = glc.unit_cell([3/2, sqrt(3)/2], [3/2, -sqrt(3)/2])
alpha, beta, gamma = [cell.add_site([x, 0]) for x in (0, 1, 2)]
bonds = glc.neighbours(cell)
# The field is the middle of the plateau at this filling. Without it a single spin
# flips at no cost. The total Sᶻ is conserved, so the field only shifts the energy.
model = glc.model(cell, spin=0.5, field=[0, 0, 1.5])
model.add_exchange(bonds, [[-2, 0, 0], [0, -2, 0], [0, 0, 1]])

def two_thirds(order):
    # Up to 28 million clusters.
    return glc.ising(model, axes=[[0, 0, 1], [0, 0, 1], [0, 0, -1]], order=order,
                     algorithm="sites", symmetry=True, limits={"max_clusters": 30_000_000})

calc = two_thirds(12)
# (<Sᶻ_α> + <Sᶻ_β>)/2 - <Sᶻ_γ>, written as an average over the three sites.
calc.add_observable("m", glc.spin("z", weights=[3/2, 3/2, -3]))
result = calc.run(threads=8)
data = {"two thirds": {"energy": result.energy.coefficients,
                       "m": result.expectation("m").coefficients}}

calc = two_thirds(11)
# <Sᶻ_α Sᶻ_β> - <Sᶻ_α Sᶻ_γ>. The αγ and βγ bonds are equivalent.
calc.add_observable("contrast", glc.bond_operator(bonds, tensors=[
    minus_half_zz if gamma in (bond.a, bond.b) else zz for bond in bonds]))
data["two thirds"]["contrast"] = calc.run(threads=8).expectation("contrast").coefficients

calc = two_thirds(10)
k_star = [1, 1]  # (4π/3, 0) in units of the reciprocal lattice vectors of this cell
calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=[k_star])
data["two thirds"]["S"] = calc.run(threads=8).variance("Sz", momentum=k_star).coefficients

# 2. Filling 1/2. Rotating the spins of the β rows by π about y turns the stripes into a
# ferromagnet with one site per cell. Sˣ and Sᶻ change sign there, and k* = (0, 2π/√3)
# becomes zero momentum. The bond [1, 1] is along a row. The others join two rows.
t, h = 0.06, 0.25
cell = glc.unit_cell([1/2, sqrt(3)/2], [1/2, -sqrt(3)/2])
site = cell.add_site([0, 0])
row, *between = [cell.bond(site, site, r) for r in ([1, 1], [1, 0], [0, 1])]

def stripes(order, fixed_field=0, **options):
    model = glc.model(cell, spin=0.5, field=[0, 0, fixed_field])
    model.add_exchange(row, [[-2*t, 0, 0], [0, -2*t, 0], [0, 0, 1]])
    model.add_exchange(between, [[2*t, 0, 0], [0, -2*t, 0], [0, 0, -1]])
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True,
                     limits={"max_clusters": 15_000_000}, **options)

calc = stripes(11, auxiliary_field=h)
calc.add_observable("m", glc.spin([0, 0, 2]))  # <Sᶻ_α> - <Sᶻ_β>
result = calc.run(threads=8)
data["half"] = {"energy": result.energy.coefficients, "m": result.expectation("m").coefficients}

calc = stripes(10, auxiliary_field=h)
# <Sᶻ_α Sᶻ_α'> - <Sᶻ_α Sᶻ_β>. The product between rows changes sign in the rotated frame.
calc.add_observable("contrast", glc.bond_operator([row, *between], tensors=[zz, half_zz, half_zz]))
data["half"]["contrast"] = calc.run(threads=8).expectation("contrast").coefficients

# GLC has no structure factor with an auxiliary field. Use a fixed field h (1 + j/1024)
# instead, for several j, and let compare.py put h (1 - λ) into the coefficients.
# The coefficient of λⁿ needs its first 10 - n derivatives in the field, so fields further
# out stop at lower order. The small steps call for quadruple precision.
data["half"]["S"] = []
for j in range(-6, 7):
    calc = stripes([9, 9, 9, 8, 8, 7, 6][abs(j)], h*(1 + j/1024), arithmetic="quad")
    calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=[[0, 0]])
    # The structure factor of the first probe at the first momentum, with all its digits.
    S = calc.run(threads=8).series("static_structure_q0_probe0")
    data["half"]["S"].append([j, [str(c) for c in S.coefficients_decimal]])
# λ¹⁰ needs no derivative, so its coefficient at the central field is enough.
calc = stripes(10, h)
calc.add_static_structure_factor({"Sz": glc.spin("z")})
data["half"]["S10"] = calc.run(threads=8).variance("Sz").coefficients[10]

with open("result.json", "w") as f:
    json.dump(data, f)
