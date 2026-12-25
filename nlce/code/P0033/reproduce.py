"""Ixert and Schmidt, Phys. Rev. B 94, 195133 (2016), arXiv:1608.05618.

Numerical linked cluster expansions about an ordered state, with J = 1 throughout. Everything
outside a cluster is held in the reference state |0>. Each bond that is cut at the edge of a
cluster then puts a field -K O on the site inside, Eq. (6). The energy of these fields in |0> is
subtracted.

Magnetic order, with spin axes rotated so that |0> has all spins up and O = Sᶻ,
  square lattice, Eq. (18)      H = Σ_<ij> [-Sᶻ_i Sᶻ_j + λ (Sʸ_i Sʸ_j - Sˣ_i Sˣ_j)]
  triangular lattice, Eq. (20)  H = Σ_<ij> [-Sᶻ_i Sᶻ_j/2 + λ (Sʸ_i Sʸ_j - Sˣ_i Sˣ_j/2)
                                            + λ (√3/2) (Sᶻ_i Sˣ_j - Sˣ_i Sᶻ_j)]
Trimerized spin-1 kagome lattice, Eq. (21), where one "site" is an up-triangle and O projects it
on its singlet,
    H = Σ_△ S_i·S_j + λ Σ_▽ S_i·S_j

The edge fields can be written into the lattice model. Let Q = O₀ - O, where O₀ is the value of O
in |0>, and let z be the number of bonds at a site. With +zK Q on every site and -K (Q_i + Q_j)
on every bond, the bonds inside a cluster cancel their part of the first term, which leaves
K Q for every bond that is cut.
"""
import csv
import json
from itertools import permutations
from math import sqrt
import numpy as np
import glc

def spin_matrices(S):
    """Sˣ, Sʸ and Sᶻ."""
    m = np.arange(S, -S - 1, -1)
    raising = np.diag(np.sqrt(S*(S + 1) - m[1:]*(m[1:] + 1)), 1)
    return (raising + raising.T)/2, (raising - raising.T)/2j, np.diag(m)

def with_edge_fields(H_site, operators, bonds, Q, K):
    """One site per cell. bonds lists (shift, [(left operator, right operator, coefficient)])."""
    z = 2*len(bonds)
    model = glc.model(glc.unit_cell([1, 0], [0, 1]))  # Only the bonds define the lattice.
    operators = {**operators, "Q": Q, "1": np.eye(len(Q))}
    site = model.add_local((H_site + z*K*Q).tolist(), {k: v.tolist() for k, v in operators.items()})
    for shift, terms in bonds:
        for left, right, coefficient in terms + [("Q", "1", -K), ("1", "Q", -K)]:
            model.add_product(site, left, site, right, shift, coefficient)
    return model, site

def magnet(lattice, S, lam, K):
    x, y, z = spin_matrices(S)
    if lattice == "square":
        terms = [("z", "z", -1), ("y", "y", lam), ("x", "x", -lam)]
        shifts = [[1, 0], [0, 1]]
    else:
        terms = [("z", "z", -1/2), ("y", "y", lam), ("x", "x", -lam/2),
                 ("z", "x", lam*sqrt(3)/2), ("x", "z", -lam*sqrt(3)/2)]
        shifts = [[1, 0], [-1, 1], [0, -1]]  # around a triangle, in the order A to C to B
    return with_edge_fields(np.zeros_like(z), {"x": x, "y": y, "z": z},
                            [(shift, terms) for shift in shifts], S*np.eye(len(z)) - z, K)

def trimers(lam, K):
    one = np.eye(3)
    operators = {}
    for name, a in zip("xyz", spin_matrices(1)):
        for corner in range(3):
            factors = [one, one, one]
            factors[corner] = a
            operators[f"{name}{corner}"] = np.kron(np.kron(factors[0], factors[1]), factors[2])

    def dot(a, b):  # S_a·S_b between two corners
        return [(f"{c}{a}", f"{c}{b}", 1) for c in "xyz"]
    H_site = sum(c * operators[left] @ operators[right]
                 for a, b in [(0, 1), (1, 2), (2, 0)] for left, right, c in dot(a, b))
    # The singlet is the antisymmetric combination of Sᶻ = 1, 0 and -1 on the three corners.
    singlet = np.zeros((3, 3, 3))
    for p in permutations(range(3)):
        singlet[p] = np.linalg.det(one[list(p)])/sqrt(6)
    projector = np.outer(singlet, singlet)
    # The λ bonds of the down-triangles, with the triangles on a triangular lattice.
    bonds = [([1, 0], dot(1, 0)), ([1, -1], dot(1, 2)), ([0, 1], dot(2, 0))]
    bonds = [(shift, [(left, right, lam*c) for left, right, c in terms]) for shift, terms in bonds]
    return with_edge_fields(H_site, operators, bonds, np.eye(27) - projector, K)

# Energy and moment <Sᶻ> against K. The panels are those of the arXiv version, and compare.py lists
# them. The order is the number of sites (sites), or for a box of L × M sites
# LM (area), L + M - 2 (arithmetic) or the longer side (extent).
area, arithmetic, extent = [glc.rectangles(ordering=o) for o in ("area", "arithmetic", "extent")]
calculations = [
    ("f2a", "f4a", "square", 1/2, 1, glc.sites()),
    ("f2b", "f4b", "square", 1/2, 1, area),
    ("f2c", "f4c", "square", 1/2, 1, arithmetic),
    ("f2d", "f4d", "square", 1/2, 1, extent),
    ("f6", None, "square", 1/2, 0.85, extent),
    ("f8a", "f8b", "square", 1, 1, extent),
    ("f9a", "f10a", "triangular", 1/2, 1, arithmetic),
    ("f9b", "f10b", "triangular", 1/2, 1, extent),
    ("f12a", "f12b", "triangular", 1, 1, extent),
]

# Evaluate at the fields K/J read from the figures, to the highest order plotted at each.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for energy_panel, moment_panel, lattice, S, lam, expansion in calculations:
    orders = {}
    for row in reference:
        if row["observable"] in (energy_panel, moment_panel):
            orders[row["x"]] = max(orders.get(row["x"], 0), int(row["power"]))
    for K, order in orders.items():
        model, site = magnet(lattice, S, lam, float(K))
        calc = glc.nlce(model, expansion=expansion, order=order, ground_state=True)
        calc.add_expectation("moment", glc.operator(site, "z"))
        result = calc.run(threads=8)
        E = result.energy_per_cell
        data.setdefault(energy_panel, {})[K] = {n: E.at_order(n)[0] for n in E.orders}
        if moment_panel:
            m = result.expectation("moment", per="cell")
            data.setdefault(moment_panel, {})[K] = {n: m.at_order(n)[0] for n in m.orders}

# Kagome lattice in clusters of up to two triangles, against K at λ = 0.82 in Fig. 13 and against
# λ at K = 0.05 in Fig. 14. Fields of 6K are for the remark in compare.py.
for panel in ("f13", "f14"):
    data[panel] = {}
    for x in [row["x"] for row in reference if row["observable"] == panel]:
        lam, K = (0.82, float(x)) if panel == "f13" else (float(x), 0.05)
        data[panel][x] = {}
        for multiple in (1, 6):
            model, site = trimers(lam, multiple*K)
            calc = glc.nlce(model, expansion=glc.sites(), order=2, ground_state=True)
            data[panel][x][multiple] = calc.run(threads=8).energy_per_cell.at_order(2)[0]

with open("result.json", "w") as f:
    json.dump(data, f)
