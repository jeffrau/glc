"""Hellmund and Janke, Phys. Rev. E 74, 051113 (2006), Eq. (12). Potts model on hypercubic lattices, Eq. (1),

    H = -J Σ_<ij> δ(s_i, s_j),  s = 1, ..., q.
The paper finds the critical coupling v_c as a series in 1/σ, σ = 2D - 1, from the zeros of 1/χ in
D dimensions. High-temperature series of χ for q = 2 in D = 1 to 8 and q = 3 in D = 1 to 3.
"""
import json
import numpy as np
import glc
import glc.experimental as ex

data = {"q=2": [], "q=3": []}

# q = 2 is the Ising model, δ(s, s') = (1 + σσ')/2 with signs σ, so β here is βJ/2.
# GLC has three directions. Bonds of length 17 and 17² along the same axes serve as the directions
# 4 to 8. Going back to the start along both kinds takes 18 steps or more, beyond the order used.
for D in range(1, 9):
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    for direction in range(D):
        neighbour = [0, 0, 0]
        neighbour[direction % 3] = 17**(direction//3)
        model.add_exchange(site, site, neighbour, -1)
    # The order counts two powers of β that belong to the field, so 16 gives χ through β¹⁴.
    calc = ex.renormalized_high_temperature(model, order=16, arithmetic="rational")
    calc.add_observable("s", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("s").coefficients[1:]
    data["q=2"].append([str(c) for c in chi])

# q = 3, with a local space of three states and the projectors P_s onto them. δ(s, s') = Σ_s P_s P_s'.
# χ is the response of P_0 through β⁴. The lattice symmetry only saves time.
projectors = {str(s): np.diag([int(s == t) for t in range(3)]) for s in range(3)}
for D in range(1, 4):
    cell = glc.unit_cell(*np.eye(D).tolist())
    site = cell.add_site([0]*D)
    model = glc.model(cell, sites={site: glc.local_space(np.zeros((3, 3)), projectors, physical_spins=1)})
    for s in projectors:
        model.add_product(glc.neighbours(cell), s, s, -1)
    calc = glc.high_temperature(model, order=6, symmetry=True)
    calc.add_observable("P0", glc.operator(site, "0"))
    chi = calc.run(threads=8).susceptibility("P0").coefficients[1:]
    data["q=3"].append([c.real for c in chi])

with open("result.json", "w") as f:
    json.dump(data, f)
