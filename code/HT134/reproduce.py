"""Sixth moments in Eqs. (4.1), (5.1) and (6.1), I(1) = 1."""
import json
from itertools import product
import glc

data = {}
for d in (1, 2, 3):
    cell = glc.unit_cell(*[[int(i == j) for j in range(d)] for i in range(d)])
    cell.add_site([0] * d)
    displacements = [a for a in product(range(7 if d == 1 else 4), repeat=d)
                     if sum(a) <= (6 if d == 1 else 3)]
    for spin in (.5, 1, 1.5, 2):
        for ratio in range(-3, 5) if d == 1 else [0]:
            m = glc.model(cell, spin=spin)
            # Eq. (3.3) sums both orientations of each link.
            m.add_exchange(glc.neighbours(cell), -2)
            if ratio:
                m.add_exchange(glc.neighbours(cell, shell=2), -2*ratio)
            c = glc.frequency_moments(m, order=6)
            c.add_observable("z", glc.spin("z"))
            r = c.run(threads=1)
            data[f"{d},{spin},{ratio}"] = {"".join(map(str,a)):
                r.frequency_correlation("z", delta=list(a))[6].real for a in displacements}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
