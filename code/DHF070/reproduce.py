"""Fig. 2(a). Ising expansions of two ordered bilayer energies in units of J."""
import json
import glc

# Rotate the down spins about x. The transverse exchange is the perturbation.
def exchange(j, alignment):
    return [[j, 0, 0], [0, alignment*j, 0], [0, 0, alignment*j]]

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 3], dimension=2)
a, b = cell.add_site([0, 0, 0]), cell.add_site([0, 0, 1])
data = {}
for phase, rung, sign in [("AF1", 1.2, -1), ("AF2", 0.4, 1)]:
    m = glc.model(cell, spin=0.5)
    m.add_exchange(a, b, [0, 0], exchange(rung, sign))
    for shift in ([1, 0], [0, 1]):
        for i in (a, b):
            for j in (a, b):
                bond = exchange(1, -1) if i == j else exchange(0.2, -sign)
                m.add_exchange(i, j, shift, bond)
    # The order-ten expansion has 3,298,200 symmetry orbits.
    calc = glc.ising(m, axes=[[0, 0, 1]]*2, order=10, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 4_000_000})
    calc.add_observable("moment", glc.spin("z"))
    r = calc.run(threads=8)
    data[phase] = dict(rung=rung, cross=0.2, energy=r.energy.coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
