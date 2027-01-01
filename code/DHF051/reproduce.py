"""Trebst et al., Phys. Rev. Lett. 85, 4373 (2000), Figs. 1–3.
Spin-1/2 Heisenberg dimers with unit intradimer exchange. The ladder has
two leg bonds of strength 1/2. The alternating chain has a single weak
bond λ = (1−δ)/(1+δ). The unit of chain energy is (1+δ)J.
"""
import json
import glc

def pair_series(ladder):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0]), cell.add_site([0.5])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    if ladder:
        for site in (a, b):
            model.add_exchange(site, site, [1], 1)
    else:
        model.add_exchange(b, a, [1], 1)
    options = {} if ladder else {"wave_storage": "sparse"}
    calc = glc.local_product(model, blocks=[[a, b]], order=7 if ladder else 11,
                             limits={"max_local_workspace_bytes": (6 if ladder else 16) << 30},
                             **options)
    calc.add_two_particle()
    return calc.run(threads=1)

ladder, chain = pair_series(True), pair_series(False)
# The fixed-momentum panel uses λ = i/40, plotted against δ.
fixed = {(1-i/40)/(1+i/40): i/40 for i in range(22)}
grid = {("fixed", n, x) for n in (6, 11) for x in fixed}
grid.update(("ladder", 7, i/20) for i in range(8, 21))
singlet = (set(range(0, 87, 2)) - {26, 28, 36}) | set(range(87, 101))
triplet = set(range(70, 85, 2)) | set(range(85, 101))
for n, points in [(6, singlet), (11, triplet)]:
    grid.update(("binding", n, i/100) for i in points)

# K/π on the ladder and 2K/π on the chain give twice the momentum in cycles per cell.
data = []
for panel, n, x in sorted(grid):
    if panel == "fixed" and x == 1:
        continue
    result = ladder if panel == "ladder" else chain
    q = 0.5 if panel == "fixed" else x/2
    coupling = fixed[x] if panel == "fixed" else (0.5 if panel == "ladder" else 0.25)
    p, = result.pair_spectrum([[q]], at=coupling, order=n, solver="green",
                              mesh=128, max_mesh=16384, tolerance=1e-10)
    if not p["mesh_converged"]:
        raise ArithmeticError((panel, n, x))
    data.append([panel, n, x, p["continuum"][0][0],
                 [[s.multiplicity, s.energy] for s in p.bound_states]])

with open("result.json", "w") as file:
    json.dump(data, file)

