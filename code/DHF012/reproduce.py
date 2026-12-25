"""Zheng, Gelfand, Singh, Oitmaa and Hamer, Phys. Rev. B 55, 11377 (1997).

Spin-1/2 Heisenberg model for CaV4O9 on the one-fifth-depleted square lattice, Eq. (1),
    H = J1 Σ S_i·S_j + J1' Σ S_i·S_k + J2 Σ S_i·S_l + J2' Σ S_i·S_m.
J1 joins nearest neighbours and J2 second neighbours in the same four-spin plaquette.
J1' and J2' do the same for spins on different plaquettes. Three expansions are done here.
  dimer        in J1/J1' about the strong J1' bonds, with J2 = J2' = 0
  plaquette    in λ = J1'/J1 = J2'/J2 about isolated plaquettes, at fixed γ = J2/J1
  temperature  in β = 1/T, for the uniform susceptibility
"""
import json
from math import pi
import glc

# One plaquette per cell, with its spins at the corners of a unit square.
cell = glc.unit_cell([2, 1], [-1, 2], coordinates="cartesian")
plaquette = a, b, c, d = [cell.add_site(r) for r in ([0, 0], [1, 0], [1, 1], [0, 1])]
first, second = glc.neighbours(cell), glc.neighbours(cell, shell=2)
data = {}

# Dimer expansion, Eq. (10) and Table V. Each cell has two J1' bonds at right angles.
# Exchange inside a block is the unperturbed part. The rest is multiplied by J1/J1'.
model = glc.model(cell, spin=0.5)
model.add_exchange(first, 1)
dimers = [[c, a.at([1, 0])], [d, b.at([0, 1])]]
energy = glc.local_product(model, blocks=dimers, order=9, symmetry=True).run().energy
calc = glc.local_product(model, blocks=dimers, order=7, symmetry=True)
calc.add_excitations()
triplet = calc.run(threads=8)

# The path of Fig. 14 in steps of π/12, from (0, 0) to (π, 0), (π, π) and back. The dimer
# centres form a square lattice of unit spacing, and its axes define qx and qy.
path = ([[pi*i/12, 0] for i in range(12)] + [[pi, pi*i/12] for i in range(12)]
        + [[pi*i/12, pi*i/12] for i in range(12, 0, -1)])
# A cell translation is (1, 1) or (1, -1) in these axes. The paper does not say which way its
# singlets point. Equal hops along x and y, as in Table V, need singlets that change sign from
# cell to cell. This adds 1/2 to both components of the momentum.
bands = triplet.band_branches([[1/2 + (qx + qy)/(2*pi), 1/2 + (qx - qy)/(2*pi)]
                               for qx, qy in path])
data["dimer"] = {"energy": energy.coefficients, "path": path,
                 "bands": [[branch["energy"] for branch in point["branches"]] for point in bands]}

# Plaquette expansion, Tables III and IV. A plaquette has a triplet at energy J1 and a singlet
# at 2(1 - γ)J1. They cross at γ = 1/2, so both are kept, as levels 1 to 4. At γ = 0.9 the
# singlet alone is level 1. The paper goes to order 6 for the triplet and 7 for the singlet.
data["plaquette"] = {}
for gamma, order in [(0.1, 5), (0.3, 5), (0.5, 6), (0.7, 5), (0.9, 6)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(first, 1)
    model.add_exchange(second, gamma)
    # The largest clusters have 28 spins. Only nonzero amplitudes are stored.
    calc = glc.local_product(model, blocks=[plaquette], order=order, symmetry=True,
                             wave_storage="sparse")
    calc.add_excitations(levels=[[1] if gamma == 0.9 else [1, 2, 3, 4]])
    result = calc.run(threads=8)
    # The triplet at (π, π) and the singlet at (0, 0).
    gaps = {}
    for name, q, states in [("triplet", [1/2, 1/2], 3), ("singlet", [0, 0], 1)]:
        for branch in result.branches(q):
            if branch.multiplicity == states:
                gaps[name] = branch.energy.coefficients
    data["plaquette"][gamma] = gaps

# Susceptibility, Tables I and II. The coefficient of β^(m+1) in χ is a homogeneous
# polynomial of degree m in the two couplings, so m + 1 pairs (A, B) determine it.
#   Table I   A = J1, B = J1', with J2 = J2' = 0. The paper goes to m = 14, here 10.
#   Table II  A = J1 = J1', B = J2 = J2'. The paper goes to m = 10, here 7.
# With one coupling zero, both tables are done to the paper's order.
inside = [bond for bond in first if not any(bond.shift)]
between = [bond for bond in first if any(bond.shift)]
couplings = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (1, -2),
             (2, 1), (2, -1), (1, 3), (1, -3), (3, 1), (3, -1)]
data["chi"] = {}
for table, bonds, last, last_mixed in [("table_I", (inside, between), 14, 10),
                                       ("table_II", (first, second), 10, 7)]:
    data["chi"][table] = []
    for A, B in couplings[:last_mixed + 2]:
        model = glc.model(cell, spin=0.5)
        if A:
            model.add_exchange(bonds[0], A)
        if B:
            model.add_exchange(bonds[1], B)
        # The order counts two powers of β that belong to the field. Table II needs 813,000
        # clusters. The default limit is 100,000.
        calc = glc.high_temperature(model, order=(last_mixed if A and B else last) + 2,
                                    symmetry=True, arithmetic="rational",
                                    limits={"max_clusters": 1_000_000})
        calc.add_observable("Sz", glc.spin("z"))
        chi = calc.run(threads=8).susceptibility("Sz")
        data["chi"][table].append({"A": A, "B": B, "chi": [str(x) for x in chi.coefficients]})

with open("result.json", "w") as f:
    json.dump(data, f)
