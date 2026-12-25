"""Oitmaa, Plischke and Winchester, Phys. Rev. B 29, 1321 (1984), Table I, Appendix, Figs. 1-2.

Spin-1/2 Ising model in a transverse field at infinite temperature, Eq. (1),
    H = -J Σ_<ij> σᶻ_i σᶻ_j - Γ Σ_i σˣ_i,
with Pauli matrices σ. The moments of the spin correlation function are, Eq. (9),
    μ_n(R) = 2⁻ᴺ Tr(σᶻ_0 [H, ... [H, σᶻ_R]]),  with n commutators.
Units 2J = 1, so that Γ = α/2 with α = Γ/J. Odd moments vanish.

Three calculations: the face-centred cubic lattice through n = 12, the chain through n = 20,
and the small graphs of the Appendix through n = 12. Table I and the Appendix list the powers
of α separately. Seven values of α give them in compare.py.
"""
import json
from itertools import product
import glc

# In terms of S = σ/2, the exchange is -4J = -2 and the field is 2Γ = α.
exchange = [[0, 0, 0], [0, 0, 0], [0, 0, -2]]
sigma_z = glc.spin([0, 0, 2])
ratios = [1, 2, 3, 4, 5, 6, 7]  # α = Γ/J

# Face-centred cubic lattice, with the cube edge a = 1. Displacements in units of the three
# lattice vectors: the same site and its first, second and third neighbours, which are
# (0, ½, ½), (1, 0, 0) and (1, ½, ½). They belong to 1, f₁, f₂ and f₃ in Table I.
displacements = {"f0": [0, 0, 0], "f1": [1, 0, 0], "f2": [-1, 1, 1], "f3": [0, 1, 1]}
cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0])
cell.add_site([0, 0, 0])
fcc = {name: [] for name in displacements}
for alpha in ratios:
    model = glc.model(cell, spin=0.5, field=[alpha, 0, 0])
    model.add_exchange(glc.neighbours(cell), exchange)
    calc = glc.frequency_moments(model, order=12)
    calc.add_observable("σz", sigma_z)
    result = calc.run()
    for name, delta in displacements.items():
        mu = result.frequency_correlation("σz", delta=delta)
        fcc[name].append(mu.real[::2])  # n = 0, 2, 4, ...

# Chain with Γ/J = 2, panel (c) of both figures.
model = glc.model()
site = model.add_spin(0.5, field=[2, 0, 0])
model.add_exchange(site, site, [1], exchange)
calc = glc.frequency_moments(model, order=20)
calc.add_observable("σz", sigma_z)
chain = calc.run().frequency_correlation("σz").real[::2]

# The Appendix. Bonds of each graph, with its numbering of the sites, and the pairs of
# initial and final sites.
graphs = {
    "G1": ("", "11"),
    "G2": ("12", "11"),
    "G3": ("12 23", "11 22"),
    "G4": ("12 23 31", "11 12"),
    "G5": ("12 23 34", "11 22"),
    "G6": ("12 13 14", "11 22"),
    "G7": ("12 23 34 41", "13"),
    "G8": ("12 23 31 14", "11 22 12 23"),
    "G9": ("12 13 14 15", "11 22"),
    "G10": ("12 23 14 15", "11 22"),
    "G11": ("12 23 34 41 13", "11 22 12 13"),
    "G12": ("12 13 23 34 25", "23"),
    "G13": ("12 13 23 14 15", "12"),
    "G14": ("12 13 14 15 16", "11"),
    "G15": ("12 23 34 41 13 15", "11 33 13"),
    # Not in the Appendix, but it contributes to α⁴ f₁ at n = 12. Three triangles share bond 12.
    "three triangles": ("12 13 23 14 24 15 25", "12"),
}
contributions = {}
for name, (bonds, pairs) in graphs.items():
    bonds, pairs = bonds.split(), pairs.split()
    sites = sorted(set("1" + "".join(bonds)))
    contributions[name] = {pair: [] for pair in pairs}
    for alpha in ratios:
        # The contribution of a graph contains only terms in which every bond has acted. It is
        # the alternating sum of the moments over all choices of the bonds that are kept.
        total = {pair: [0]*7 for pair in pairs}
        for kept in product([0, 1], repeat=len(bonds)):
            model = glc.model()
            spins = {site: model.add_spin(0.5, field=[alpha, 0, 0]) for site in sites}
            for keep, (i, j) in zip(kept, bonds):
                if keep:
                    model.add_exchange(spins[i], spins[j], [0], exchange)
            calc = glc.frequency_moments(model, order=12)
            calc.add_observable("σz", sigma_z)
            result = calc.run()
            sign = (-1)**kept.count(0)
            for i, j in pairs:
                mu = result.frequency_correlation(("σz", spins[i]), ("σz", spins[j]))
                for k in range(7):
                    total[i + j][k] += sign*mu.real[2*k]
        for pair in pairs:
            contributions[name][pair].append(total[pair])

with open("result.json", "w") as f:
    json.dump({"alpha": ratios, "fcc": fcc, "chain": chain, "graphs": contributions}, f)
