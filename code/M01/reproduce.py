"""Gelfand, Singh and Huse, J. Stat. Phys. 59, 1093 (1990), Tables III-VIII.

Ground states of nearest-neighbour antiferromagnets with spin 1/2 or 1, Eqs. (1.1)-(1.3):
    H = Σ_<ij> λ_ij [ (S_i,S_j)_Δ - β (S_i·S_j)² ],   (S_i,S_j)_Δ = SᶻSᶻ + Δ (SˣSˣ + SʸSʸ),
with λ_ij = 1 on the bonds of a dimer covering and λ on all others.
Tables III and VI expand in Δ about the Néel state (Ising expansion), at fixed λ.
Tables IV, V, VII and VIII expand in λ about separate dimers, at fixed Δ and β.
For each model: the energy, the staggered structure factor and its correlation length,
and the staggered magnetization or the staggered susceptibility.
"""
import json
import numpy as np
import glc

data = {}
staggered = glc.spin("z", weights=[1, -1])  # Sᶻ on one sublattice minus Sᶻ on the other

# ---- Table III: spin-1/2 chain, Ising expansion ----
# A π rotation about y of every second spin turns the Néel state into all spins up.
model = glc.model()
model.add_spin(0.5)
model.add_exchange(glc.neighbours(model.cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=22, algorithm="sites", symmetry=True)
calc.add_observable("M", glc.spin("z"))
result = calc.run()
data["ising"] = {"E": result.energy.coefficients, "M": result.expectation("M").coefficients}

# ---- Table VI: spin-1 chain, Ising expansions for bonds alternating between 1 and λ ----
for lam, order in [(1, 18), (0.8, 16), (0.4, 16)]:
    model = glc.model(glc.unit_cell([2]))
    a, b = model.add_spin(1, [0]), model.add_spin(1, [1])
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], lam)
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=order, algorithm="sites", symmetry=True)
    calc.add_observable("M", staggered)
    calc.add_static_structure_factor({"z": staggered}, momenta=[[0]])
    result = calc.run(threads=2)  # Eight threads would exceed GLC's default memory limit at order 18.
    data[f"i{lam}"] = {"E": result.energy.coefficients, "M": result.expectation("M").coefficients,
                       "zz": result.variance("z", momentum=[0]).coefficients}
    if lam == 1:
        data["i1"]["length²"] = result.correlation_length_squared("z", momentum=[0]).coefficients

# ---- Tables IV and V: spin 1/2, expansions about dimers along x ----
# Primitive vectors of the dimer lattice (Fig. 1). The Néel state has the wavevector q in this cell.
lattices = {"chain": ([[2]], [0], 7),
            "columnar": ([[2, 0], [0, 1]], [0, 0.5], 6),
            "staggered": ([[2, 0], [1, 1]], [0, 0], 5),
            "honeycomb": ([[1.5, 3**0.5/2], [1.5, -3**0.5/2]], [0, 0], 6)}
for name, (vectors, q, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    dimer = [cell.add_site([x, 0][:len(vectors)]) for x in (0, 1)]
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.local_product(model, blocks=[dimer], order=order, symmetry=True)
    calc.add_static_structure_factor({"z": staggered}, momenta=[q])
    result = calc.run()
    data[name] = {"E": result.energy.coefficients,
                  "zz": result.variance("z", momentum=q).coefficients,
                  "length²": result.correlation_length_squared("z", momentum=q).coefficients}
    calc = glc.local_product(model, blocks=[dimer], order=order, symmetry=True)
    calc.add_static_response(staggered, wavevector=q)
    data[name]["chi"] = calc.run().static_response().susceptibility.coefficients
    if name == "chain":  # Table IV has the energy to order 15.
        calc = glc.local_product(model, blocks=[dimer], order=15, symmetry=True)
        data[name]["E"] = calc.run().energy.coefficients

# ---- Tables VII and VIII: spin-1 chain, expansions about dimers ----
# A dimer is one GLC site with nine states |m₁,m₂>.
raising = np.diag([2**0.5, 2**0.5], 1)
S = [(raising + raising.T)/2, (raising - raising.T)/2j, np.diag([1, 0, -1])]
left = [np.kron(s, np.eye(3)) for s in S]
right = [np.kron(np.eye(3), s) for s in S]
operators = {}
for side, spin in (("left", left), ("right", right)):
    for i in range(3):
        operators[f"{side}{i}"] = spin[i]
        for j in range(3):  # Q_ij = (S_i S_j + S_j S_i)/2
            operators[f"{side}{i}{j}"] = (spin[i] @ spin[j] + spin[j] @ spin[i])/2
operators["S·S"] = sum(l @ r for l, r in zip(left, right))
# The staggered field couples to Sᶻ₁ - Sᶻ₂, which is ±2 on the states |1,-1> and |-1,1>.
# With ±1 there instead, the susceptibility becomes the one printed in Tables VII and VIII
# (see compare.py), so both are calculated.
operators["z"] = left[2] - right[2]
operators["z halved"] = np.sign(operators["z"])

def dimers(n, delta, beta):
    """Infinite chain for n = 1, otherwise n dimers in an open chain."""
    model = glc.model(glc.unit_cell([2*n]))
    strong = sum(d * (l @ r) for d, l, r in zip((delta, delta, 1), left, right))
    H0 = strong - beta * operators["S·S"] @ operators["S·S"]
    # The offsets are the positions of the two spins in the dimer, needed for μ₂.
    sites = [model.add_local(H0, operators, [2*i], physical_spins=2,
                             offsets={"left0": [0], "left2": [0], "right0": [1], "right2": [1]})
             for i in range(n)]
    links = [(sites[0], sites[0], [1])] if n == 1 else [(a, b, [0]) for a, b in zip(sites, sites[1:])]
    for a, b, shift in links:
        # (S₁·S₂)² = Σ_ij Q_ij(1) Q_ij(2) - S₁·S₂/2
        for i, d in enumerate((delta, delta, 1)):
            model.add_product(a, f"right{i}", b, f"left{i}", shift, d + beta/2)
            for j in range(3):
                if beta:
                    model.add_product(a, f"right{i}{j}", b, f"left{i}{j}", shift, -beta)
    return model, sites, links

for name, delta, beta, order in [("a0.6", 0.6, 0, 4), ("a1", 1, 0, 5), ("a1.6", 1.6, 0, 4),
                                 ("b1", 1, 1, 5), ("b50", 1, 50, 5)]:
    model, (site,), _ = dimers(1, delta, beta)
    calc = glc.local_product(model, order=order)
    calc.add_static_structure_factor(
        {c: glc.components([glc.operator(site, f"left{i}"), glc.operator(site, f"right{i}", -1)])
         for i, c in ((0, "x"), (2, "z"))}, momenta=[[0]])
    calc.add_observable("(Sz)²", glc.operator(site, "left22"))
    result = calc.run()
    data[name] = {"E": result.energy.coefficients,
                  "(Sz)²": result.expectation("(Sz)²", per="cell").coefficients}
    for c in ("x", "z"):
        data[name][c+c] = result.variance(c, momentum=[0]).coefficients
        data[name]["length² "+c] = result.correlation_length_squared(c, momentum=[0]).coefficients
    for key, field in (("chi", "z"), ("chi halved", "z halved")):
        calc = glc.local_product(model, order=order)
        calc.add_static_response(glc.operator(site, field))
        data[name][key] = calc.run().static_response().susceptibility.coefficients

    # At Δ = 1 the energy goes to λ¹¹, and in Table VIII the dimerization D = <S₁·S₂> - <S₀·S₁>
    # goes to λ¹⁰. Between singlets a weak bond acts at least twice, or once if it is also the
    # bond being measured. Up to these orders no more than five weak bonds in a row contribute.
    # The difference between open chains of six and five dimers is then the value per dimer of
    # the infinite chain.
    if delta == 1:
        E, D = [], []
        for n in (5, 6):
            model, sites, links = dimers(n, delta, beta)
            calc = glc.local_product(model, order=11)
            calc.add_observable("D", glc.components(
                [glc.product(model.cell.bond(a, b, shift), f"right{i}", f"left{i}")
                 for a, b, shift in links for i in range(3)] +
                [glc.operator(a, "S·S", -1) for a in sites]))
            result = calc.run(threads=8)
            E.append(result.energy_per_cell.coefficients)
            D.append(result.expectation("D", per="cell").coefficients[:11])
        data[name]["E"] = [(y - x)/2 for x, y in zip(*E)]  # two spins in a dimer
        data[name]["D"] = [y - x for x, y in zip(*D)]

with open("result.json", "w") as f:
    json.dump(data, f)
