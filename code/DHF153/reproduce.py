import json, glc
outputs = {}
"""Strong single-ion antiferromagnet. Keep −D Sz² and J Sz Sz in H₀."""

sx, sy, sz = glc.spin_components()
data = []
chain = ([1],)
square = ([1, 0], [0, 1])
triangle = ([1, 0], [0.5, 3**0.5 / 2])
for basis in (chain, square, triangle):
    dimension = len(basis)
    # Γ, a generic point and the zone corner in reciprocal-cell coordinates.
    q = [[0] * dimension, [0.25] * dimension, [0.5] * dimension]
    if basis == triangle:
        q.append([1 / 3, -1 / 3])  # K
    for D in (2, -2):
        for spin in (1, 1.5, 2, 2.5, 3):
            cell = glc.unit_cell(*basis)
            model = glc.model(cell, field=[0, 0, 40])  # Saturates even S=3 with D<0.
            model.add_spin(spin, [0] * dimension, onsite=-D * sz**2)
            bonds = glc.neighbours(cell)
            model.add_exchange(bonds, 1)
            # Eq. (45) adds the triangle correction for S=1, D>0.
            order = 3 if spin == 1 and D > 0 else 2
            calc = glc.ising(model, axes=[[0, 0, 1]], order=order)
            calc.add_two_particle()
            result = calc.run(threads=1)
            # The two deviations can occupy one site or two adjacent sites.
            poles = result.pair_bound_series(q, cutoff=4, mesh=8)
            data.append([len(bonds), spin, D, result.band_branches(q), poles])

outputs["base"] = data

"""On-site n-magnon mode of the easy-axis chain with J = 1."""
import json, glc

_, _, sz = glc.spin_components()
data = []
for s, n in [(1.5,3),(2,3),(2,4)]:
    m = glc.model(field=[0,0,40])
    a = m.add_spin(s,[0],onsite=-2*sz**2)
    m.add_exchange(a,a,[1],1)
    calc = glc.ising(m,axes=[[0,0,1]],order=n)
    calc.add_excitations(levels=[[n]])
    r = calc.run(threads=3)
    data.append([s,n,r.band_branches([[0],[.125],[.25],[.5]])])

outputs["multi"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
