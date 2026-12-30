"""Tang, Iyer and Rigol, Phys. Rev. B 91, 161109(R) (2015), Figs. 2 and 5(a).

The clean initial chain has hopping 1/2, repulsion 5/2 and zero chemical potential.
Fig. 2 is interpreted as fermion momentum. Measure both that and the boson alternative.
The site expansion through 14 is the difference of extensive open results at 14 and 13.
"""
import json
from itertools import combinations
from math import fsum
import numpy as np
import glc

# Local states are empty and occupied. X creates or removes a particle. Z is 1 - 2n.
create = np.array([[0., 0.], [1., 0.]])
x = create + create.T
z = np.diag([1., -1.])
identity = np.eye(2)
exchange = [(create, create.T, -0.5), (create.T, create, -0.5), (z, z, 0.625)]

def measure(length, distant):
    """One GLC cell contains the entire open interval. Group sites only to measure strings."""
    # Each half of a string fits in at most two blocks. Use a second grouping for j >= 12.
    cuts = [0, 3, 7, 11, length] if distant else [0, 3, 6, 9, 12, length]
    middle = cuts[2]
    blocks = [range(a, b) for a, b in zip(cuts, cuts[1:])]
    operators = [{} for sites in blocks]

    def tensor(sites, factors):
        out = np.eye(1)
        for i in sites:
            out = np.kron(out, factors.get(i, identity))
        return out

    def register(label, factors):
        parts = []
        for k, sites in enumerate(blocks):
            if any(i in factors for i in sites):
                operators[k][label] = tensor(sites, factors).tolist()
                parts.append(k)
        return parts

    # Number conservation and real hopping give <b†_i b_j> = <X_i X_j>/2.
    # For fermions include the Jordan–Wigner parity at every strictly interior site.
    means, halves, pairs = {}, {}, {}
    for i, j in combinations(range(length), 2):
        if i + j >= length or (j >= 12) != distant:
            continue  # use reflection for the other half of the interval
        for kind in ("fermion", "boson"):
            label = f"{kind}_{i}_{j}"
            factors = {i: x, j: x}
            if kind == "fermion":
                factors.update({k: z for k in range(i+1, j)})
            if j < middle or i >= middle:
                means[label] = register(label, factors)
            else:
                left, right = f"{kind}_{i}", f"{kind}_{j}"
                halves[left] = register(left, {k: op for k, op in factors.items() if k < middle})
                halves[right] = register(right, {k: op for k, op in factors.items() if k >= middle})
                pairs[label] = left, right

    model = glc.model()
    sites = []
    for k, block in enumerate(blocks):
        h = np.zeros((2**len(block), 2**len(block)))
        for i in block[:-1]:
            for a, b, weight in exchange:
                h += weight*tensor(block, {i: a, i+1: b})
        for q, (a, b, _) in enumerate(exchange):
            operators[k][f"right{q}"] = tensor(block, {block[-1]: a}).tolist()
            operators[k][f"left{q}"] = tensor(block, {block[0]: b}).tolist()
        sites.append(model.add_local(h.tolist(), operators[k], position=[k/len(blocks)]))

    def bond(i, j):
        return model.cell.bond(sites[i], sites[j], [0])

    for k in range(len(blocks)-1):
        for q, (_, _, weight) in enumerate(exchange):
            model.add_product(bond(k, k+1), f"right{q}", f"left{q}", weight)

    def probe(label, parts):
        if len(parts) == 1:
            return glc.operator(sites[parts[0]], label)
        return glc.product(bond(*parts), label, label)

    calc = glc.nlce(model, order=1, expansion=glc.cells(), temperatures=[2.],
                    arithmetic="double", dense_solver="mkl",
                    limits={"nlce_plan_sectors": True, "nlce_measurement_basis": False,
                            "nlce_sector_streaming": True, "max_states": 20000,
                            "max_local_workspace_bytes": 1024000000})
    if means:
        calc.add_expectation({k: probe(k, parts) for k, parts in means.items()})
    calc.add_static_structure_factor({k: probe(k, parts) for k, parts in halves.items()})
    result = calc.run(threads=1)
    values = {k: result.expectation(k, per="cell").at_order(1)[0]/2 for k in means}
    # A half-string changes particle number, so both one-point means vanish.
    for k, (left, right) in pairs.items():
        corr = result.connected_correlation(left, right, [0], per="cell")
        values[k] = corr.at_order(1)[0].real/2
    return values

intervals = {}
for length in (13, 14):
    values = measure(length, False) | measure(length, True)
    intervals[length] = {}
    for kind in ("fermion", "boson"):
        # On-site occupancy is exactly 1/2 at half filling.
        sums = [length/2]
        for r in range(1, 14):
            sums.append(fsum(values[f"{kind}_{i}_{i+r}"]*(1 if 2*i+r == length-1 else 2)
                             for i in range(length-r) if 2*i+r < length))
        intervals[length][kind] = sums

# Fig. 5(a). Energy after the quench is conserved. At half filling <n_i - 1/2> = 0,
# so every binary field pattern has the same mean energy in the initial state.
model = glc.model()
site = model.add_spin(0.5)
link = model.add_exchange(site, site, [1], [[-1, 0, 0], [0, -1, 0], [0, 0, 2.5]])
temperatures = [i/10 for i in range(1, 11)]
calc = glc.nlce(model, temperatures=temperatures, expansion=glc.rectangles(),
                order=14, arithmetic="double", dense_solver="eigen")
calc.add_expectation("energy", glc.bond_operator(link.bond, [[-2, 0, 0], [0, -2, 0], [0, 0, 2]]))
energy = calc.run(threads=8).expectation("energy")
with open("result.json", "w") as f:
    json.dump({"intervals": intervals, "temperatures": temperatures,
               "energy": {n: energy.at_order(n) for n in (13, 14)}}, f)
