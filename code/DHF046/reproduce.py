"""Seifert, Gritsch, Wagner, Joshi, Brenig, Vojta and Schmidt, Phys. Rev. B 98, 155101 (2018).

Bilayer Kitaev models, Eqs. (1) to (5). Two honeycomb layers m = 1, 2 of spin 1/2, one
directly above the other,
    H = -K Σ_m Σ_<ij> Sᵅ_{m,i} Sᵅ_{m,j} + J⊥ Σ_i S_{1,i}·S_{2,i}.
The component α depends on the direction of the bond <ij>. The three directions have
α = x, y, z in layer 1 and, in layer 2,
    AA  x, y, z      AB  y, z, x      AC  x, z, y.
Ground-state energy and one-triplet energies at Γ, expanded in K/J⊥ about decoupled
interlayer dimers. J⊥ = 1.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# One interlayer dimer on each sublattice of the honeycomb, with a spin in each layer.
# Only the connections between cells matter, so every position is left at the origin.
a = [cell.add_site([0, 0]) for layer in (1, 2)]
b = [cell.add_site([0, 0]) for layer in (1, 2)]

data = {}
for stacking, layer2 in {"AA": "xyz", "AB": "yzx", "AC": "xzy"}.items():
    model = glc.model(cell, spin=0.5)
    for dimer in (a, b):
        model.add_exchange(*dimer, [0, 0], 1)
    for layer, components in enumerate(["xyz", layer2]):
        # The three bonds lead from a to b in these cells.
        for shift, component in zip([[0, 0], [1, 0], [0, 1]], components):
            axis = "xyz".index(component)
            kitaev = [[0]*3 for _ in range(3)]
            kitaev[axis][axis] = -1
            model.add_exchange(a[layer], b[layer], shift, kitaev)

    # Exchange inside a dimer is the unperturbed part.
    calc = glc.local_product(model, blocks=[a, b], order=9)
    calc.add_excitations()
    result = calc.run(threads=8)
    data[stacking] = {"energy": result.energy_per_cell.coefficients,
                      "gamma": result.band_branches([[0, 0]])[0]}

with open("result.json", "w") as f:
    json.dump(data, f)
