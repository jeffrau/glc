"""Reiter, Phys. Rev. B 5, 222 (1972). Heisenberg paramagnet on the sc and bcc lattices.

    H = -½ Σ_{i,j} V_ij S_i·S_j,  Eq. (2.1) with ħ = 1,
so each bond has -V S_i·S_j. Here V = 1 between nearest neighbours.
Second and fourth frequency moments <ωⁿ>_q of the spectral density χ''(q, ω)/ω, Eq. (2.15), for
spin 1/2, 1 and 5/2. At infinite temperature they are M_n/M_0, where
    M_n = Σ_r exp(iq·r) <Sᶻ_0 [H, [H, ... Sᶻ_r]]>  (n commutators).
"""
import json
from itertools import combinations_with_replacement
import glc

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    for S in [0.5, 1, 2.5]:
        model = glc.model(cell, spin=S)
        model.add_exchange(glc.neighbours(cell), -1)
        # At q = 0 large terms cancel to zero, so quadruple precision is needed.
        calc = glc.frequency_moments(model, order=4, arithmetic="quad")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run()
        # Wavevectors q = (i b1 + j b2 + l b3)/4 with i ≤ j ≤ l from 0 to 2, where b1, b2, b3
        # are the primitive reciprocal lattice vectors.
        for q in combinations_with_replacement(range(3), 3):
            M = result.frequency_moments("Sz", momentum=[n/4 for n in q]).real
            data["{},{},{}{}{}".format(lattice, S, *q)] = {"2": M[2]/M[0], "4": M[4]/M[0]}

with open("result.json", "w") as f:
    json.dump(data, f)
