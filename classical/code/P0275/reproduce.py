"""Shapir and Aharony, J. Phys. C 15, 1361 (1982), Tables 3 and 4. Ising model in a random field.

    H = -J Σ_<ij> S_i S_j - Σ_i H_i S_i,  S = ±1,  with independent Gaussian fields H_i,
K = βJ and λ = [H²]/J², on the FCC lattice and on hypercubic lattices in d dimensions.

This uses the replica method of the paper's section 2.2. Take R copies of the system in the
same fields. Averaging exp(βH_i Σ_a S_i^a) over a Gaussian field gives
    exp(λK²/2 (Σ_a S_i^a)²) = const × exp(λK² Σ_(a<b) S_i^a S_i^b),
an Ising model with exchange K inside each copy and λK² between copies of the same site.
For R → 0 its susceptibility per spin becomes the average of k_BT χ over the fields.
compare.py takes that limit.
"""
import json
from itertools import combinations
import glc
import glc.experimental as ex

# GLC works in powers of a single β. The exchange inside a copy is 1 and the exchange between
# copies is the large integer G, so the digits of an exact coefficient in base G show
# how many exchanges of each kind it has.
G = 10**21

data = {}
for lattice in (2, 3, "fcc", 4, 5, 6, 8, 10):
    if lattice == "fcc":
        # In the primitive vectors of the FCC lattice.
        steps = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 0], [1, 0, -1], [0, 1, -1]]
    else:
        # GLC has three lattice directions. In more dimensions the steps are powers of 8 along
        # these three. A closed loop that mixes 1 and 8 needs nine steps, more than K⁷ has.
        steps = [[8**(k//3) if axis == k % 3 else 0 for axis in range(3)] for k in range(lattice)]

    data[lattice] = []
    for copies in range(1, 5):
        cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
        spins = [cell.add_site([a/5, 0, 0]) for a in range(copies)]  # offset only to keep them apart
        model = glc.model(cell, spin=glc.classical_ising())
        for spin in spins:
            for step in steps:
                model.add_exchange(spin, spin, step, -1)
        for a, b in combinations(spins, 2):
            model.add_exchange(a, b, [0, 0, 0], -G)

        # Order K⁷ with k exchanges λK² has 7 - k exchanges in all, and compare.py needs up to
        # k + 1 copies for it. The order counts two more powers of β that belong to the field.
        calc = ex.renormalized_high_temperature(model, order=10 - copies, arithmetic="rational")
        calc.add_observable("S", glc.spin("z"))
        chi = calc.run().susceptibility("S").coefficients
        data[lattice].append([str(c) for c in chi[1:]])  # β⁰, β¹, ... of k_BT χ per spin

with open("result.json", "w") as f:
    json.dump(data, f)
