"""Ruby lattice, Fig. S10. Coupling λ = J₁/(2h) and gaps in units of 2h."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([2, 2*sqrt(3)], [-2, 2*sqrt(3)])
sites = [cell.add_site([x/2, y*sqrt(3)/2])
         for x, y in [(0, 2), (-1, 1), (1, 1), (-1, -1), (1, -1), (0, -2)]]
# Pairs of basis labels from Fig. 1 followed by the shift of the second cell.
shells = {
    1: [(1,2,0,0), (1,3,0,0), (2,3,0,0), (4,5,0,0), (4,6,0,0), (5,6,0,0)],
    2: [(1,4,1,0), (1,5,0,1), (2,4,0,0), (2,6,0,1), (3,5,0,0), (3,6,1,0)],
    3: [(1,6,0,1), (1,6,1,0), (2,5,0,0), (2,5,0,1), (3,4,0,0), (3,4,1,0)]}

gaps = {}
for shell, momentum in [(2, [1/3, -1/3]), (3, [0, 0])]:
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    for i, j, u, v in shells[1] + shells[shell]:
        model.add_exchange(sites[i-1], sites[j-1], [u, v], [[4,0,0], [0,0,0], [0,0,0]])
    calc = glc.ising(model, axes=[[0, 0, 1]]*6, order=11, algorithm="abstract_graphs")
    calc.add_excitations()
    result = calc.run(threads=6)
    bands, = result.band_branches([momentum])
    gaps[shell] = min(bands["branches"], key=lambda b: b["energy"][1])["energy"]

with open("result.json", "w") as f:
    json.dump(gaps, f)
