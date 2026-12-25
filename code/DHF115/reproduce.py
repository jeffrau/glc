"""Hemmatiyan et al., J. Phys.: Condens. Matter 27, 155601 (2015). Kondo-necklace model, Eq. (9),

    H = J0 Σ_i s_i·τ_i + J Σ_<ij> (ηx τˣ_i τˣ_j + ηy τʸ_i τʸ_j + ηz τᶻ_i τᶻ_j),
with a local spin s and an itinerant spin τ, both 1/2, on each site of a chain, square or
cubic lattice. The local exchange is isotropic (Δ = 1). Everything is expanded in λ = J/J0
about independent s-τ singlets, with J0 = 1:
  - ground-state energy, through λ⁴ and in one case λ⁸,
  - energy of one triplet, through λ³,
  - correlations τ·τ on a bond and s·τ on a site, through λ³,
  - ground-state energy of n coupled chains (ladders), Eq. (17), through λ⁴.
"""
import json
import glc

axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

def necklace(d, eta):
    """Hypercubic lattice in d dimensions. Returns the model, the block and the bonds."""
    cell = glc.unit_cell(*axes, dimension=d)
    # The position of s inside the cell plays no part.
    tau, s = cell.add_site([0]*d), cell.add_site([0.25]*d)
    local = cell.bond(tau, s, [0]*d)
    neighbours = [cell.bond(tau, tau, step[:d]) for step in axes[:d]]
    model = glc.model(cell, spin=0.5)
    model.add_exchange(local, 1)
    model.add_exchange(neighbours, [[eta[0], 0, 0], [0, eta[1], 0], [0, 0, eta[2]]])
    return model, [[tau, s]], local, neighbours

data = {"energy": {}, "hopping": {}, "correlation": {}}
for d in 1, 2, 3:
    # Energy per spin at η = (1,1,0) and (1,1,1).
    for name, eta in [("XY", (1, 1, 0)), ("Heisenberg", (1, 1, 1))]:
        model, blocks, _, _ = necklace(d, eta)
        order = 8 if d == 1 and name == "Heisenberg" else 4  # Table 3 goes to λ⁸.
        calc = glc.local_product(model, blocks=blocks, order=order)
        data["energy"][f"{d}D {name}"] = calc.run().energy.coefficients

    # Triplet hopping at ηx = ηy = 1. Four values of ηz fix its polynomial in ηz, which is
    # at most cubic at order λ³.
    for eta_z in 0, 0.5, 0.75, 1:
        model, blocks, _, _ = necklace(d, (1, 1, eta_z))
        calc = glc.local_product(model, blocks=blocks, order=3)
        calc.add_excitations()
        # Triplet states 0 and 1 are the degenerate pair t± that the paper follows. State 2 is t⁰.
        data["hopping"][f"{d}D {eta_z}"] = [
            [shift, [c.real for c in series]]
            for (i, j, shift), series in calc.run().hopping.items() if i == j == 0]

    # Correlations at the anisotropic point η = (1, 1/2, 1/4).
    model, blocks, local, neighbours = necklace(d, (1, 0.5, 0.25))
    for name, bond in [("local", local), ("edge", neighbours[0])]:
        for axis, n in zip("xyz", axes):
            product = [[a*b for b in n] for a in n]  # for example τˣ_i τˣ_j
            calc = glc.local_product(model, blocks=blocks, order=3)
            calc.add_observable("pair", glc.bond_operator([bond], product))
            pair = calc.run().expectation("pair", per="cell")
            data["correlation"][f"{d}D {name} {axis}"] = pair.coefficients

# Ladders of n necklaces, periodic along the legs and open across them, with isotropic
# exchange J along the legs and J' = xJ between neighbouring legs.
for n in 2, 3, 4:
    cell = glc.unit_cell([1])
    legs = [[cell.add_site([0]), cell.add_site([0.25])] for _ in range(n)]  # τ and s
    for x in 0, 0.5, 1:
        model = glc.model(cell, spin=0.5)
        for i, (tau, s) in enumerate(legs):
            model.add_exchange(tau, s, [0], 1)
            model.add_exchange(tau, tau, [1], 1)
            if i > 0:
                model.add_exchange(legs[i-1][0], tau, [0], x)
        calc = glc.local_product(model, blocks=legs, order=4)
        data["energy"][f"ladder {n} x={x}"] = calc.run().energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
