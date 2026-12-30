"""Schamriß, Lenke, Mühlhauser and Schmidt, Phys. Rev. B 105, 184425 (2022), Eqs. (16)-(25) and
Tables III to VI.

K layers of the toric code on the square lattice, coupled by an Ising interaction, Eq. (1),
    H = -J_s Σ_s,κ A_s,κ - J_p Σ_p,κ B_p,κ - I Σ_j,κ σᶻ_j,κ σᶻ_j,κ+1,  κ = 1 ... K.
All B_p,κ are conserved and stay +1. The product of A_s,κ over the layers is conserved too. If
it is +1, the vertex s has K-1 pseudospins μ_s,β between the layers, and Eq. (11) gives
    H = -J_s Σ_s (μᶻ_s,1 + Σ_β μᶻ_s,β μᶻ_s,β+1 + μᶻ_s,K-1) - I Σ_<ss'>,β μˣ_s,β μˣ_s',β.
This leaves out the constant from J_p. Ground-state energy and gap in two limits:
  low   small I, in powers of I/J_s
  high  small J_s, in powers of J_s/I
"""
import json
import numpy as np
import glc

def stack(planes, periodic=False):
    """Eq. (11) with J_s = I = 1, for S = μ/2. A periodic stack closes on itself in place of
    having two end planes."""
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1], dimension=2)
    spins = [cell.add_site([0, 0, i/(planes + 1)]) for i in range(planes)]
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    for spin in spins if periodic else spins[1:-1]:
        model.set_g(spin, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])  # only the end planes have a field
    along_stack, in_plane = np.diag([0, 0, -4]).tolist(), np.diag([-4, 0, 0]).tolist()
    for a, b in zip(spins, spins[1:]):
        model.add_exchange(a, b, [0, 0], along_stack)
    for spin in spins:
        for step in ([1, 0], [0, 1]):
            model.add_exchange(spin, spin, step, in_plane)
    if periodic:
        model.add_exchange(spins[-1], spins[0], [0, 0], along_stack)
    return model, spins

# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
limits = {"max_clusters": 7_000_000}
data = {}

# Tables III to VI, K = 3 and 4. The paper goes to order 14 for the energies, 11 for the low
# gap, and 8 (K = 3) or 7 (K = 4) for the high gap.
orders = {3: {"low energy": 12, "low gap": 10, "high energy": 11, "high gap": 8},
          4: {"low energy": 11, "low gap": 9, "high energy": 10, "high gap": 7}}
for K, order in orders.items():
    model, spins = stack(K - 1)

    # Low: about μᶻ = 1. The unperturbed blocks are the stacks of pseudospins at each vertex.
    calc = glc.local_product(model, blocks=[spins], order=order["low energy"], symmetry=True,
                             limits=limits)
    low_energy = calc.run(threads=8).energy_per_cell.coefficients
    # The gap is that of one reversed pseudospin, with exact fractions. Each term reverses two
    # pseudospins in the same plane β, so the excitation stays in its plane. Its energy at zero
    # momentum is the sum of the hopping amplitudes over all distances.
    calc = glc.ising(model, axes=[[0, 0, 1]]*len(spins), order=order["low gap"],
                     algorithm="sites", symmetry=True, arithmetic="rational", limits=limits)
    calc.add_excitations()
    result = calc.run(threads=8)
    planes = []
    for plane in range(len(spins)):
        amplitudes = [series for (a, b, distance), series in result.hopping.items()
                      if a == b == plane]
        planes.append([sum(terms) for terms in zip(*amplitudes)])
    data[f"K{K} low"] = {"energy": low_energy, "planes": planes,
                         "exact energy": result.energy_per_cell.coefficients_text}

    # High: about μˣ = 1. One reversed pseudospin costs 8I.
    calc = glc.ising(model, axes=[[1, 0, 0]]*len(spins), order=order["high energy"],
                     algorithm="sites", symmetry=True, limits=limits)
    high_energy = calc.run(threads=8).energy_per_cell.coefficients
    calc = glc.ising(model, axes=[[1, 0, 0]]*len(spins), order=order["high gap"],
                     algorithm="sites", symmetry=True)
    calc.add_excitations()
    branches = calc.run(threads=8).branches([0, 0])
    data[f"K{K} high"] = {"energy": high_energy, "gamma": [branch["energy"] for branch in branches]}

# Eq. (23), K = 3. In the low limit both pseudospins of a vertex reversed together cost the
# same 4J_s as one of them. All three excitations of the block are followed to second order.
model, spins = stack(2)
calc = glc.local_product(model, blocks=[spins], order=2)
calc.add_excitations()
data["K3 low"]["gamma"] = [branch["energy"] for branch in calc.run().branches([0, 0])]

# The general formulas at second order, for K = 5 and 6 at momentum zero and (π/2, 0). GLC
# gives momenta in units of 2π.
for K in [5, 6]:
    model, spins = stack(K - 1)
    for limit, calc in [("low", glc.local_product(model, blocks=[spins], order=2)),
                        ("high", glc.ising(model, axes=[[1, 0, 0]]*len(spins), order=2))]:
        calc.add_excitations()
        result = calc.run()
        data[f"K{K} {limit}"] = {
            "energy": result.energy_per_cell.coefficients,
            "gamma": [branch["energy"] for branch in result.branches([0, 0])],
            "off": [branch["energy"] for branch in result.branches([1/4, 0])]}

# Eq. (21), K → ∞. At second order an excitation moves by at most two planes, so a periodic
# stack of eight planes gives the same gap.
model, spins = stack(8, periodic=True)
calc = glc.ising(model, axes=[[1, 0, 0]]*len(spins), order=2)
calc.add_excitations()
data["periodic"] = {"gamma": [branch["energy"] for branch in calc.run().branches([0, 0])]}

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # the exact fractions become text
