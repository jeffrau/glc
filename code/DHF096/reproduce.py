"""Uhrig, Phys. Rev. Lett. 79, 163 (1997). Spin-1/2 model of CuGeO3, Fig. 1.

Dimerized chains in a plane, H = Σ J_ij S_i·S_j, with the strong bonds shifted by one spin
from each chain to the next. In units of the strong bond J, the exchange is
    λ   weak bonds of a chain
    λα  second neighbours in a chain
    μ   facing spins of neighbouring chains
    μβ  spins of neighbouring chains, one step apart along the chain
1. Hopping amplitudes of one triplet in powers of λ and μ about isolated strong bonds.
2. Magnetic susceptibility of the same plane without dimerization, in powers of 1/T.
"""
import json
from itertools import product
import glc

# 1. One strong bond per cell, from left to right. From one strong bond to the next is x - y
# along a chain, and x or y to the chain above.
cell = glc.unit_cell([1, 0], [0, 1])
left, right = cell.add_site([0, 0]), cell.add_site([0, 0])
hops = {"t0": (0, 0), "t10": (1, -1), "t20": (2, -2), "t30": (3, -3),
        "t11": (1, 0), "t21": (2, -1), "t31": (3, -2),
        "t23": (1, 1), "t22": (2, 0), "t32": (3, -1), "t34": (2, 1), "t33": (3, 0)}

def hopping(mu, A, B, order):
    alpha, beta = (1 - A)/2, (1 - B)/2  # The paper uses A = 1 - 2α and B = 1 - 2β.
    model = glc.model(cell, spin=0.5)
    model.add_exchange(left, right, [0, 0], 1)
    for i, j, shift, J, frustration in [(right, left, [1, -1], 1, alpha),  # λ = 1
                                        (right, left, [1, 0], mu, beta),
                                        (left, right, [0, 1], mu, beta)]:
        model.add_exchange(i, j, shift, J)
        for spin in (left, right):
            model.add_exchange(spin, spin, shift, J*frustration)
    # All exchange except the strong bonds is multiplied by the expansion parameter.
    calc = glc.local_product(model, blocks=[[left, right]], order=order)
    calc.add_excitations()
    t = calc.run().hopping
    # The three triplet states hop alike. Take the first one.
    return {name: [c.real for c in t.get((0, 0, (x, y, 0)), [0]*(order + 1))]
            for name, (x, y) in hops.items()}

# The coefficient of order n is a polynomial in μ, A and B of degree n or less in each. Four
# values of each fix it up to n = 3. The paper has the fourth order for A = B = 0 only, and a
# fifth value of μ fixes that one.
values = [-1, 0, 1/2, 1]
grid = list(product([-1, -1/2, 1/2, 1], values, values)) + [(0, 0, 0)]
data = {"hopping": [{"mu": mu, "A": A, "B": B, "t": hopping(mu, A, B, 4 if A == B == 0 else 3)}
                    for mu, A, B in grid]}

# 2. One spin per cell, chains along the first axis. The coefficients of Eq. (4) are linear and
# quadratic in the four couplings, so couplings of 1, one or two at a time, give all of them.
cell = glc.unit_cell([1, 0], [0, 1])
spin = cell.add_site([0, 0])
shifts = {"lambda": [[1, 0]], "mu": [[0, 1]], "alpha": [[2, 0]], "beta": [[1, 1], [-1, 1]]}

data["susceptibility"] = []
names = list(shifts)
for i, first in enumerate(names):
    for second in names[i:]:
        model = glc.model(cell, spin=0.5)
        for name in dict.fromkeys([first, second]):  # once if they are the same
            for shift in shifts[name]:
                model.add_exchange(spin, spin, shift, 1)
        # The order counts two powers of 1/T that belong to the field, so 4 gives χ through 1/T³.
        calc = glc.high_temperature(model, order=4)
        calc.add_observable("Sz", glc.spin("z"))
        data["susceptibility"].append([first, second, calc.run().susceptibility("Sz").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
