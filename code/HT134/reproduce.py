"""McFadden and Tahir-Kheli, Phys. Rev. B 1, 3671 (1970). Sixth moment of Heisenberg paramagnets.

Eq. (3.3) of the paper is
    H = -Σ_gf I(gf) S_g·S_f.
The sum counts each pair twice, so one bond contributes -2I S·S.
I(1) = 1 on first neighbours. The chain also has second neighbours, with T = I(2)/I(1).

The sixth frequency moment at infinite temperature follows exactly from six commutators with H,
    M(r) = <Sᶻ_0 [H,[H,[H,[H,[H,[H, Sᶻ_r]]]]]]>.
It is a polynomial with powers 2 to 4 of S(S + 1) and 0 to 6 of T, so three spins and seven
values of T determine it.
"""
import json
from itertools import product
import glc

data = {}
for d in [1, 2, 3]:  # chain, square and simple cubic lattice
    cell = glc.unit_cell(*[[int(i == j) for j in range(d)] for i in range(d)])
    cell.add_site([0]*d)
    # The six commutators bring in six bonds. M(r) needs each bond on the way from 0 to r twice,
    # so that way has at most three bonds. They reach r = 6 on the chain with second neighbours
    # and three steps along the axes with first neighbours.
    reach = 6 if d == 1 else 3
    displacements = [r for r in product(range(reach + 1), repeat=d) if sum(r) <= reach]

    for S in [0.5, 1.5, 2]:
        for T in range(-3, 4) if d == 1 else [0]:
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), -2)
            if T:
                model.add_exchange(glc.neighbours(cell, shell=2), -2*T)
            calc = glc.frequency_moments(model, order=6)
            calc.add_observable("z", glc.spin("z"))
            result = calc.run()
            data[f"{d},{S},{T}"] = {
                "".join(map(str, r)): result.frequency_correlation("z", delta=list(r))[6].real
                for r in displacements}

with open("result.json", "w") as f:
    json.dump(data, f)
