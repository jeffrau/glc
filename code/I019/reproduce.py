"""Koga, Kumada and Kawakami, J. Phys. Soc. Jpn. 68, 2373 (1999), Tables I to VI.

    H = Σ S_i·S_j + λ Σ' S_i·S_j + α λ Σ'' S_i·S_j,
Eqs. (2.1) to (2.3) with J1 = 1, J2 = λ and J3 = αλ. For Table II the paper exchanges J2 and J3.
The first sum makes isolated blocks with a singlet ground state: dimers, plaquettes, or three spins
1/2, 1, 1/2. The other two join the blocks into a lattice with two sublattices. The series are in λ
at fixed α, for the susceptibility per site in the staggered field of Eq. (2.4), h (Σ_A Sᶻ - Σ_B Sᶻ).
"""
import json
import glc

half = 1/2
right, up = [1, 0], [0, 1]
legs = [(0, 0, right), (1, 1, right)]  # along the ladders of Fig. 1
between = [(1, 0, up)]                 # between the ladders

# The spins of a block are numbered along it, or around the plaquette. A bond (i, j, shift) goes from
# spin i to spin j of the block at `shift`. Neighbours in a block are on different sublattices. q says
# if the sublattices also change places from one block to the next, along (right, up).
lattices = {
    "I":   dict(spins=[half]*2, order=8, q=[half, 0], first=legs, second=between),  # Fig. 1
    "II":  dict(spins=[half]*2, order=8, q=[half, 0], first=between, second=legs),  # Fig. 1
    "III": dict(spins=[half]*4, order=4, q=[0, 0],                                  # Fig. 4
                first=[(1, 0, right), (2, 3, right)], second=[(3, 0, up), (2, 1, up)]),
    "IV":  dict(spins=[half]*4, order=4, q=[half, half],                            # Fig. 6
                first=[(2, 0, right)], second=[(3, 1, up)]),
    "V":   dict(spins=[half, 1, half], order=4, q=[half, half],                     # Fig. 8
                first=[(2, 0, right)], second=[(0, 0, up), (1, 1, up), (2, 2, up)]),
    "VI":  dict(spins=[half, 1, half], order=4, q=[half, 0],                        # Fig. 9
                first=[(2, 0, right)], second=[(1, 0, up), (2, 1, up), (0, 2, [-1, 1])]),
}

data = {}
for table, lattice in lattices.items():
    n = len(lattice["spins"])
    cell = glc.unit_cell(right, up)
    block = [cell.add_site([0, 0]) for _ in range(n)]  # Only the bonds matter, not the positions.
    for alpha in (0, 0.2, 0.5, 1):
        model = glc.model(cell, spin=dict(zip(block, lattice["spins"])))
        for i in range(n - 1):
            model.add_exchange(block[i], block[i+1], [0, 0], 1)
        if n == 4:
            model.add_exchange(block[3], block[0], [0, 0], 1)  # closes the plaquette
        for i, j, shift in lattice["first"]:
            model.add_exchange(block[i], block[j], shift, 1)
        if alpha:
            for i, j, shift in lattice["second"]:
                model.add_exchange(block[i], block[j], shift, alpha)

        calc = glc.local_product(model, blocks=[block], order=lattice["order"])
        staggered = glc.spin("z", weights=[(-1)**i for i in range(n)])
        calc.add_static_response(staggered, wavevector=lattice["q"])
        chi = calc.run(threads=8).static_response().susceptibility
        data[f"blocks_{table}_a{round(10*alpha)}"] = chi.coefficients  # a = 10 α

with open("result.json", "w") as f:
    json.dump(data, f)
