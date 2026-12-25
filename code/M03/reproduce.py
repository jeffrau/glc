"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 5.

Spin-1/2 Heisenberg antiferromagnets at zero temperature, in two expansions.

Ising expansion, Eq. (5.2), for the simple cubic and square lattices and the chain:
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)].
Dimer expansion of the alternating chain, Eq. (5.12):
    H = Σ_i S_{2i}·S_{2i+1} + λ Σ_i S_{2i-1}·S_{2i}.
Ground-state energy, staggered magnetization and one-magnon energy, in powers of λ.
"""
import json
import glc

data = {}

# Ising expansion. Rotating the spins of sublattice B by π about y changes the signs of
# Sˣ and Sᶻ there. The Néel state becomes a ferromagnet with one site per cell and the
# staggered magnetization becomes the uniform one. Eq. (5.3) does the same with x for y.
exchange = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]

def ising(vectors, order, **options):
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), exchange)
    return glc.ising(model, axes=[[0, 0, 1]], order=order, **options)

# Table 5.1. The book goes to λ¹⁶ on the square lattice and λ¹⁴ on the simple cubic one.
lattices = {"square": ([[1, 0], [0, 1]], 14),
            "cubic": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 12)}
for name, (vectors, order) in lattices.items():
    calc = ising(vectors, order, algorithm="abstract_graphs")
    calc.add_observable("M", glc.spin("z"))
    result = calc.run(threads=8)
    data[name] = {"energy": result.energy.coefficients,
                  "moment": result.expectation("M").coefficients}

# Fig. 5.3(b): hopping amplitudes of one magnon on the simple cubic lattice, through λ¹⁰.
calc = ising(lattices["cubic"][0], 10, algorithm="abstract_graphs")
calc.add_excitations()
hopping = calc.run(threads=8).hopping
data["cubic"]["hopping"] = [[r, [c.real for c in series]] for (_, _, r), series in hopping.items()]

# Fig. 5.5: energy of the uniform chain. The book goes to λ³⁰.
# GLC allows at most 23 sites in a cluster here, which limits the order to 22.
calc = ising([[1]], 22, algorithm="sites", symmetry=True)
data["line"] = calc.run(threads=8).energy.coefficients

# Eq. (5.14) and Fig. 5.5: dimer expansion for the infinite chain. The book goes to λ²⁷.
chain = glc.model()
a, b = chain.add_spin(0.5, [0]), chain.add_spin(0.5, [0.5])
chain.add_exchange(glc.neighbours(chain.cell), 1)
# Order 25 needs up to 12 GB for each thread, above the default limit.
calc = glc.local_product(chain, blocks=[[a, b]], order=25,
                         limits={"max_support_workspace_bytes": 12 << 30})
data["dimers"] = calc.run(threads=1).energy.coefficients

# Table 5.3: total energies of open chains of two, three and four dimers, through λ⁷.
data["open chains"] = {}
for n in (2, 3, 4):
    cell = glc.unit_cell([2*n])
    spins = [cell.add_site([j]) for j in range(2*n)]
    model = glc.model(cell, spin=0.5)
    for i, j in zip(spins, spins[1:]):
        model.add_exchange(i, j, [0], 1)
    calc = glc.local_product(model, blocks=[spins[j:j+2] for j in range(0, 2*n, 2)], order=7)
    data["open chains"][n] = calc.run().energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
