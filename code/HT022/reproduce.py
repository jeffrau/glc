"""Appendix A. Mixed spins s,S per cell and ferromagnetic J=1."""
import json
import glc

sx, sy, sz = glc.spin_components()
# Each alternating chain has two nearest-neighbour links per cell.
cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([.5])
links = [cell.bond(a, b, [0]), cell.bond(b, a, [1])]

heat, chi = [], []
spins = [.5, 1, 1.5, 2, 2.5]
for i, s in enumerate(spins):
    for S in spins[i:]:  # Heat capacity is symmetric in the two spins.
        m = glc.model(cell, spin={a: s, b: S})
        m.add_exchange(links, -1)
        r = glc.high_temperature(m, order=11).run(threads=1)
        heat.append([s, S, r.heat_capacity(per="cell").coefficients])

for s in spins[:3]:
    for S in spins:
        for D in (-1, 0, 1, 2):  # Resolve all powers of the anisotropy through D³.
            m = glc.model(cell, spin={a: s, b: S})
            m.set_onsite(b, D * sz**2)
            m.add_exchange(links, -1)
            calc = glc.high_temperature(m, order=5)  # Two source derivatives leave χ through β⁴.
            for name in ("x", "z"):
                calc.add_observable(name+"s", glc.spin(name, site=a))
                calc.add_observable(name+"S", glc.spin(name, site=b))
            r = calc.run(threads=1)
            for axis in ("x", "z"):
                # The response to g s + G S is quadratic in the two moment factors.
                terms = [r.susceptibility(axis+i, axis+j, per="cell").coefficients
                         for i, j in ("ss", "sS", "SS")]
                chi.append([s, S, D, axis, terms])

with open("result.json", "w") as f:
    json.dump(dict(heat=heat, chi=chi), f, allow_nan=False)
