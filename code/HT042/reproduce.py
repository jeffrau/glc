"""Schmidt, Schnack and Luban, Phys. Rev. B 64, 224415 (2001). Molecular magnets, Sec. V.

    H = Σ_{μ<ν} J_μν s_μ·s_ν,  Eq. (1), with J > 0 antiferromagnetic.
Series of the reduced susceptibility χ̂ = χ/(gμ_B)² in β = 1/k_BT through β³, per spin and in
kelvin, for the three model molecules of the paper:
    cube      8 spins 1. J1 = 20 K within the top and bottom faces, J2 = 10 K between them.
    ring      6 spins 5/2. J1 = 20 K between nearest neighbours.
    ring_nnn  the same ring with J2 = 10 K between next-nearest neighbours.
"""
import json
import glc

J1, J2 = 20, 10
faces = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]
edges = [(i, i + 4) for i in range(4)]
nearest = [(i, (i + 1) % 6) for i in range(6)]
next_nearest = [(i, (i + 2) % 6) for i in range(6)]
molecules = {
    "cube": (8, 1, {J1: faces, J2: edges}),
    "ring": (6, 5/2, {J1: nearest}),
    "ring_nnn": (6, 5/2, {J1: nearest, J2: next_nearest}),
}

data = {}
for name, (N, s, exchanges) in molecules.items():
    # One molecule per cell and no bonds between cells. The positions play no role.
    cell = glc.unit_cell([1])
    spins = [cell.add_site([0]) for _ in range(N)]
    model = glc.model(cell, spin=s)
    for J, bonds in exchanges.items():
        for i, j in bonds:
            model.add_exchange(spins[i], spins[j], [0], J)
    # χ enters log Z as βχh²/2, so χ through β³ takes order 4.
    calc = glc.high_temperature(model, order=4)
    calc.add_observable("sz", glc.spin("z"))
    data["molecule_" + name] = calc.run().susceptibility("sz").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
