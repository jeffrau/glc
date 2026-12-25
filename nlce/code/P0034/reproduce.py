"""Piroli, Vernier, Calabrese and Rigol, Phys. Rev. B 95, 054308 (2017), Fig. 5(a,b,d,e).

Spin-1/2 XXZ chain, Eq. (1) without its constant, with S = σ/2 and Δ = 2,
    H = Σ_j [Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1} + Δ Sᶻ_j Sᶻ_{j+1}].
At t = 0 every spin is in the tilted state cos(Θ/2)|↑> + i sin(Θ/2)|↓>, Eq. (3). The long-time
average of a correlation is its value in the diagonal ensemble, Eq. (4). Numerical linked
cluster expansion for it. Order l contains the open chains of up to l sites.
"""
import json
from math import cos, pi, sin
import glc

Delta = 2
exchange = [[1, 0, 0], [0, 1, 0], [0, 0, Delta]]

# Double precision is faster for the long chains. Levels closer than the tolerance count as
# degenerate, and their coherences survive the average.
precision = dict(arithmetic="double", energy_tolerance=5e-12)

data = {}
for m in (2, 3, 4, 6):  # Θ = π/m
    tilted = [cos(pi/(2*m)), 1j*sin(pi/(2*m))]

    model = glc.model()
    a = model.add_spin(0.5)
    bonds = {1: model.add_exchange(a, a, [1], exchange),
             2: model.add_exchange(a, a, [2], 0)}  # No coupling, only a place to measure.
    # In one dimension the rectangles are the open chains.
    calc = glc.diagonal_ensemble_nlce(model, initial=glc.product_state([tilted]), order=13,
                                      expansion=glc.rectangles(), **precision)
    for d, bond in bonds.items():
        # σᶻσᶻ, and the real part of σ⁺σ⁻, at distance d
        calc.add_expectation(f"zz{d}", glc.bond_operator(bond.bond, [[0, 0, 0], [0, 0, 0], [0, 0, 4]]))
        calc.add_expectation(f"pm{d}", glc.bond_operator(bond.bond, [[1, 0, 0], [0, 1, 0], [0, 0, 0]]))
    result = calc.run(threads=8)
    # Per site, summed through chains of 1 to 13 sites.
    data[m] = {name: [result.expectation(name).at_order(l)[0] for l in range(1, 14)]
               for name in ("zz1", "zz2", "pm1", "pm2")}

    # <σᶻ_j> at each site of a single open chain, for the disconnected part at distance two.
    # It is zero for Θ = π/2, where a spin flip is a symmetry.
    if m == 2:
        continue
    data[m]["z"] = {}
    for length in range(7, 14):
        model = glc.model(glc.unit_cell([1]))
        sites = [model.add_spin(0.5, [j/length]) for j in range(length)]
        for i, j in zip(sites, sites[1:]):
            model.add_exchange(i, j, [0], exchange)
        calc = glc.diagonal_ensemble_nlce(model, initial=glc.product_state([tilted]*length),
                                          order=1, expansion=glc.cells(), **precision)
        for j, site in enumerate(sites):
            calc.add_expectation(str(j), glc.spin("z", site=site))
        result = calc.run(threads=8)
        data[m]["z"][length] = [2*result.expectation(str(j), per="cell").at_order(1)[0]
                                for j in range(length)]

with open("result.json", "w") as f:
    json.dump(data, f)
