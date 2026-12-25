"""Tucker, J. Phys. C 7, 4089 (1974). Heisenberg paramagnet on the simple cubic lattice (RbMnF3).

    H = -½ J Σ_{i,δ} S_i·S_{i+δ},  Eq. (6),
where δ runs over the nearest neighbours, so each bond has -J S_i·S_j. Here J = 1.
Sixth frequency moment of the relaxation-shape function F(k, ω) for spin 1/2, 1 and 5/2.
At infinite temperature this is M_6/M_0, where
    M_n = Σ_r exp(ik·r) <Sᶻ_0 [H, [H, ... Sᶻ_r]]>  (n commutators).
"""
import json
from itertools import combinations_with_replacement
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])

data = {}
for S in [0.5, 1, 2.5]:
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), -1)
    # At k = 0 large terms cancel to zero, so quadruple precision is needed.
    calc = glc.frequency_moments(model, order=6, arithmetic="quad")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    # Wavevectors k = (2π/a) (i, j, l)/4 with i ≤ j ≤ l from 0 to 2.
    for k in combinations_with_replacement(range(3), 3):
        M = result.frequency_moments("Sz", momentum=[n/4 for n in k]).real
        data["{},{}{}{}".format(S, *k)] = M[6]/M[0]

with open("result.json", "w") as f:
    json.dump(data, f)
