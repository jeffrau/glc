"""Tucker, J. Phys. C 11, 521 (1978). Diluted Heisenberg paramagnet at infinite temperature.

    H = -½ Σ_mn J(R_mn) c_m c_n S_m·S_n,  Eq. (1), spin 1/2.
The sum counts each bond twice, so a bond has exchange -J. The occupation c_n of a site is
1 with probability c and 0 otherwise, independently of the other sites. The frequency
moments of the correlation function in Eq. (3) are averages over the spins and the
occupations. For sites a distance R apart they are
    M_n(R) = <[H,[H,...[H, c_R Sᶻ_R]...]] c_0 Sᶻ_0>  (n commutators),  n ≤ 6.

A site is given the two states of the spin and v vacant states, on which every spin operator
is zero. H does not mix the two kinds. At infinite temperature all states are equally
likely, so each site is occupied with probability c = 2/(2 + v).
"""
import json
import numpy as np
import glc

J = 2  # nearest neighbours

def moments(cell, exchange, v, separations):
    """M_0, M_1, ..., M_6 for each separation, given in lattice vectors."""
    Sx, Sy, Sz = [np.pad(np.array(s)/2, (0, v)) for s in
                  ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    no_field = np.zeros((2 + v, 2 + v))
    model = glc.model(cell)
    site = model.add_local(no_field, {"x": Sx, "y": Sy, "z": Sz}, [0]*cell.dimension)
    for shell, coupling in enumerate(exchange, start=1):
        for S in "xyz":
            model.add_product(glc.neighbours(cell, shell=shell), S, S, -coupling)
    calc = glc.frequency_moments(model, order=6)
    calc.add_observable("Sz", glc.operator(site, "z"))
    result = calc.run()
    return {name: [c.real for c in result.frequency_correlation("Sz", delta=R)]
            for name, R in separations.items()}

data = {}
for v in [0, 1, 2]:  # c = 1, 2/3, 1/2. The model names start with the number of states, 2 + v.
    # Chain with second-neighbour exchange ratio·J.
    for name, ratio in [("line", 0), ("line+.5", 0.5), ("line-.5", -0.5), ("line+1", 1)]:
        exchange = [J, ratio*J] if ratio else [J]
        data[f"{2+v},{name}"] = moments(glc.unit_cell([1]), exchange, v, {str(x): [x] for x in range(7)})

    # Fcc lattice, with separations in units of half the edge of the cube.
    fcc = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
    separations = {f"{x}{y}{z}": [(y + z - x)//2, (z + x - y)//2, (x + y - z)//2]
                   for x, y, z in [(0, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 1), (2, 2, 0),
                                   (2, 2, 2), (3, 1, 0), (3, 2, 1), (3, 3, 0)]}
    data[f"{2+v},fcc"] = moments(fcc, [J], v, separations)

with open("result.json", "w") as f:
    json.dump(data, f)
