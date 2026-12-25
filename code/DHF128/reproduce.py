"""Tandon et al., Phys. Rev. B 59, 396 (1999). Spin-1/2 ladders in a magnetic field.

Three legs a and rungs n, Eq. (2), with the rungs open or closed to a triangle,
    H = J' Σ S_{a,n}·S_{a+1,n} + J Σ S_{a,n}·S_{a,n+1} - h Σ Sᶻ_{a,n},
and two legs with one diagonal, Eq. (36),
    H = J' Σ S_{1,n}·S_{2,n} + J2 Σ S_{a,n}·S_{a,n+1} + 2 J1 Σ S_{1,n}·S_{2,n+1} - h Σ Sᶻ_{a,n}.
Expansion about isolated rungs with J' = 1. On a magnetization plateau every rung is in the
same state. A spin wave changes one rung to the state nearest in energy.
"""
import json
import glc

data = {}

def spin_wave(model, rung):
    """Energy of the spin wave at k = 0, π/2 and π, as a series in the couplings between rungs."""
    calc = glc.local_product(model, blocks=[rung], order=2)
    calc.add_excitations()
    # There is a single branch. With triangular rungs it is twofold degenerate.
    return [point["branches"][0]["energy"]
            for point in calc.run().band_branches([[0], [1/4], [1/2]])]

# Three legs. The field selects the plateau, with magnetization ms on every rung.
open_rung = [(0, 1), (1, 2)]
triangle = open_rung + [(2, 0)]
for equation, rung_bonds, h in [
        ("23", open_rung, 1.75),   # ms = 3/2, one rung changed to 1/2
        ("25", open_rung, 1.25),   # ms = 1/2, one rung changed to 3/2
        ("29", open_rung, 0.25),   # ms = 1/2, one rung changed to -1/2
        ("33", triangle, 1.75)]:   # ms = 3/2, one rung changed to 1/2
    model = glc.model(field=[0, 0, h])
    legs = [model.add_spin(0.5) for _ in range(3)]
    for a, b in rung_bonds:
        model.add_exchange(legs[a], legs[b], [0], 1)
    for leg in legs:
        model.add_exchange(leg, leg, [1], 1)  # J
    data[equation] = spin_wave(model, legs)

# Two legs. Three choices of the couplings separate the terms in J1², J2² and J1 J2.
for equation, h in [("39", 1.25),   # ms = 1, one rung changed to 0
                    ("41", 0.75)]:  # ms = 0, one rung changed to 1
    for name, J1, J2 in [("J1", 1, 0), ("J2", 0, 1), ("both", 1, 1)]:
        model = glc.model(field=[0, 0, h])
        leg1, leg2 = model.add_spin(0.5), model.add_spin(0.5)
        model.add_exchange(leg1, leg2, [0], 1)
        if J1:
            model.add_exchange(leg1, leg2, [1], 2*J1)
        if J2:
            model.add_exchange(leg1, leg1, [1], J2)
            model.add_exchange(leg2, leg2, [1], J2)
        data[f"{equation} {name}"] = spin_wave(model, [leg1, leg2])

# Three legs with open rungs on the plateau ms = 1/2: spin density of a leg and correlations
# of neighbours along it. Leg 1 is an outer leg, equal to leg 3 by reflection. Leg 2 is the
# center one. The result does not depend on the field within the plateau.
model = glc.model(field=[0, 0, 0.75])
legs = [model.add_spin(0.5) for _ in range(3)]
for a, b in open_rung:
    model.add_exchange(legs[a], legs[b], [0], 1)
bonds = [model.add_exchange(leg, leg, [1], 1).bond for leg in legs]
for i in (1, 2):
    for name, operator in [
            ("z", glc.spin("z", site=legs[i-1])),
            ("zz", glc.bond_operator([bonds[i-1]], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])),
            ("pm", glc.bond_operator([bonds[i-1]], [[1, 0, 0], [0, 1, 0], [0, 0, 0]]))]:
        calc = glc.local_product(model, blocks=[legs], order=1)
        calc.add_observable(name, operator)
        data[f"{name}{i}"] = calc.run().expectation(name, per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
