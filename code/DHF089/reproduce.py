"""Dusuel, Kamfor, Schmidt, Thomale and Vidal, Phys. Rev. B 81, 064412 (2010).

Two models on the square lattice, in Pauli matrices, expanded about the Ising limit:
    transverse-field Ising (TFIM), Eq. (1) with J = 1/2, in powers of h,
        H = -½ Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i,
    XXZ antiferromagnet, Eq. (4), in powers of λ,
        H = ½ Σ_<ij> [σᶻ_i σᶻ_j + λ (σˣ_i σˣ_j + σʸ_i σʸ_j)].
For each model: the ground-state energy, the hopping of one magnon (a flipped spin) and the
hopping of a bound pair of magnons on neighbouring sites.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
bonds = glc.neighbours(cell)

# GLC multiplies everything except the SᶻSᶻ exchange by the expansion parameter, h or λ.
# With σ = 2S, σσ/2 is 2SS.
tfim = glc.model(cell, spin=0.5, field=[2, 0, 0])
tfim.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -2]])

# Turn the spins of one sublattice by π around x, as in Eq. (6). The Néel state becomes the
# ferromagnet along z, and the y and z terms change sign.
xxz = glc.model(cell, spin=0.5)
xxz.add_exchange(bonds, [[2, 0, 0], [0, -2, 0], [0, 0, -2]])

up = [[0, 0, 1]]  # reference state

def energy(model, order):
    return glc.ising(model, axes=up, order=order).run().energy.coefficients  # per site

def magnon(model, order):
    """Hopping amplitudes of one flipped spin."""
    # Clusters of sites are much faster here than the default clusters of bonds.
    calc = glc.ising(model, axes=up, order=order, algorithm="sites")
    calc.add_excitations()
    return {f"{x},{y}": [c.real for c in t]
            for (_, _, (x, y, _)), t in calc.run().hopping.items()}

def pair(model, order):
    """Hopping amplitudes of a pair, which is horizontal (h) or vertical (v)."""
    # The XXZ model needs more clusters than the default limit of 100,000.
    calc = glc.ising(model, axes=up, order=order, limits={"max_clusters": 500_000})
    # Two neighbouring flips break six bonds. Separate ones break eight.
    calc.add_isolated_pair(bare_energy=6, momenta=[[0, 0]])
    pairs = calc.run(threads=8)["isolated_pair"]
    kinds = {(1, 0, 0): "h", (0, 1, 0): "v"}
    relative = [tuple(p["relative"]) for p in pairs["pair_types"]]
    hopping = {}
    for term in pairs["hamiltonian"]:
        a, b = relative[term["row"]], relative[term["column"]]
        # GLC gives the displacement of the first spin of the pair. The paper uses the centre.
        x, y = [r + (b[i] - a[i])/2 for i, r in enumerate(term["displacement"][:2])]
        hopping[f"{kinds[a]}{kinds[b]} {x},{y}"] = [c[0] for c in term["coefficients"]]
    return hopping

data = {"tfim": {"energy": energy(tfim, 14), "magnon": magnon(tfim, 12), "pair": pair(tfim, 10)},
        "xxz": {"energy": energy(xxz, 10), "magnon": magnon(xxz, 8), "pair": pair(xxz, 8)}}

with open("result.json", "w") as f:
    json.dump(data, f)
