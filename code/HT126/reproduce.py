"""Mason and Tucker, J. Phys. C 13, 837 (1980). Anisotropic paramagnet with diluted bonds.

    H = -½ Σ_mn Σ_α c^α_mn J_α S^α_m S^α_n,  α = x, y, z,  Eq. (2).
The sum counts each bond twice, so a bond has exchange -J_α. The switches c^α_mn are
independent: each is 1 with probability c_α and 0 otherwise. Frequency moments at infinite
temperature, averaged over the switches,
    <[H,[H,...[H, Sᶻ_f]...]] Sᶻ_i>  (n commutators).

Eq. (3) writes them as a sum over diagrams. The weight of a diagram with initial and final
sites i and f is the part of the moment that uses every bond of the diagram. Calculated
here for Diagrams 1 (one bond, sites 1-2), 2 (open chain 1-2-3) and 3 (triangle), for
three spins and several J_α and c_α.
"""
import json
from itertools import product
from math import fsum, prod
import glc

# Bonds, highest n, and the pairs i-f listed in the paper.
diagrams = {
    "D1": ([(0, 1)], 6, ["11", "12"]),
    "D2": ([(0, 1), (1, 2)], 6, ["11", "12", "13", "22"]),
    "D3": ([(0, 1), (1, 2), (2, 0)], 4, ["11", "12"]),
}
concentrations = [(1, 1, 1), (1/2, 2/3, 1/3)]

def bond_weight(switches, c):
    """Probability of the three switches of a bond, less 1 if all are off.

    The product of these weights over the bonds averages over the switches and subtracts
    the average without each bond. What is left uses every bond.
    """
    probability = prod(p if on else 1 - p for on, p in zip(switches, c))
    return probability if any(switches) else probability - 1

data = {}
for S, *J in product([0.5, 1, 1.5], [1, 2], [1, 3], [1, 2]):
    names = {c: ",".join(map(str, (S, *J, *c))) for c in concentrations}
    data.update({name: {} for name in names.values()})
    for diagram, (bonds, order, pairs) in diagrams.items():
        terms = {(c, pair): [] for c in concentrations for pair in pairs}
        for setting in product(product([0, 1], repeat=3), repeat=len(bonds)):
            if not any(map(any, setting)):
                continue  # no exchange, so no moments
            model = glc.model()
            sites = [model.add_spin(S) for _ in range(len(set(sum(bonds, ()))))]
            for (i, j), switches in zip(bonds, setting):
                if any(switches):
                    jx, jy, jz = (-on*x for on, x in zip(switches, J))
                    model.add_exchange(sites[i], sites[j], [0], [[jx, 0, 0], [0, jy, 0], [0, 0, jz]])
            calc = glc.frequency_moments(model, order=order)
            calc.add_observable("Sz", glc.spin("z"))
            result = calc.run()
            for pair in pairs:
                i, f = (("Sz", sites[int(k) - 1]) for k in pair)
                moments = result.frequency_correlation(i, f, [0]).real[2::2]
                for c in concentrations:
                    weight = prod(bond_weight(switches, c) for switches in setting)
                    terms[c, pair].append([weight*m for m in moments])
        for (c, pair), rows in terms.items():
            data[names[c]][diagram + pair] = [fsum(column) for column in zip(*rows)]  # n = 2, 4, ...

with open("result.json", "w") as f:
    json.dump(data, f)
