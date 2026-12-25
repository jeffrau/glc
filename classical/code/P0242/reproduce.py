"""Brankov, Przystawa and Praveczki, J. Phys. C 5, 3387 (1972), Eqs. (7)–(16) and Table 2.

Ising ferromagnet of spin S with a crystal field, on the cubic lattices, Eqs. (1)–(3) and (15),
    H = -(J/S²) Σ_ij Sᶻ_i Sᶻ_j - (D/S²) Σ_j (Sᶻ_j)² - (μH/S) Σ_j Sᶻ_j.
The first sum runs over i and j separately, so each bond counts twice. The susceptibility is
expanded in J at fixed D/kT, through fifth order. D enters only through the weights of the
values of Sᶻ at one site. The units here are J/S² = 1.
"""
import json
import glc

lattices = {"sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
            "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
            "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0])}
# D = 0, where all values of Sᶻ have the same weight. Spin 1/2 is also the limit D → ∞,
# with only Sᶻ = ±S left.
spins = {"doublet": 1/2, "one": 1, "half": 3/2, "two": 2}
exchange = [[0, 0, 0], [0, 0, 0], [0, 0, -2]]

data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    bonds = glc.neighbours(cell)
    models = {}
    for name, spin in spins.items():
        models[name] = glc.model(cell, spin=spin)
        models[name].add_exchange(bonds, exchange)

    # S = 1 with exp(-D/kT) = 2. The weights 1, 2, 1 of Sᶻ = -1, 0, 1 are those of the sum of
    # two spins 1/2 on each site. Their positions within the cell play no role.
    cell = glc.unit_cell(*vectors)
    halves = [cell.add_site([0, 0, 0]), cell.add_site([0.1, 0, 0])]
    models["finiteone"] = glc.model(cell, spin=1/2)
    for bond in bonds:
        for a in halves:
            for b in halves:
                models["finiteone"].add_exchange(a, b, bond.shift, exchange)

    for name, model in models.items():
        # The order counts two powers of 1/kT that belong to the field.
        calc = glc.high_temperature(model, order=7, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        chi = calc.run(threads=8).susceptibility("Sz", per="cell").coefficients
        data[lattice + name] = [str(c) for c in chi[1:]]  # Σ_j <Sᶻ_0 Sᶻ_j>

with open("result.json", "w") as f:
    json.dump(data, f)
