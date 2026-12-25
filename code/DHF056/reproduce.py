"""Cabra, Honecker and Pujol, Phys. Rev. Lett. 79, 5126 (1997), Eqs. (3) and (5) to (7).

Spin-1/2 ladder with N legs in a magnetic field, Eq. (1),
    H = J' Σ_i,x S_i,x·S_i+1,x + J Σ_i,x S_i,x·S_i,x+1 - h Σ_i,x Sᶻ_i,x,
where i counts the legs and x the rungs. A rung is an open chain or a ring of N spins. Series
in J/J' about isolated rungs with J' = 1.

The magnetization has a plateau where the rung ground state has an excitation gap. A flip that
raises Sᶻ costs hc - h, where hc is the upper end of the plateau. A flip that lowers Sᶻ costs
h - hc, where hc is the lower end.
"""
import json
import glc

# Legs, shape of the rung, field in units of J' and highest power of J/J'. At J = 0 an open
# rung of three spins has Sᶻ = 1/2 for 0 < h < 3/2. A small h makes lowering Sᶻ the cheapest
# flip, and an h near 3/2 makes it raising Sᶻ. All spins point up at h = 5/2.
ladders = {
    "two legs": (2, "open", 0, 4),
    "three legs, lower end": (3, "open", 0.2, 3),
    "three legs, upper end": (3, "open", 1.3, 3),
    "three legs, saturated": (3, "open", 2.5, 3),
    "ring of four, saturated": (4, "ring", 2.5, 3),
    "ring of five, saturated": (5, "ring", 2.5, 3),
}
data = {}
for name, (legs, shape, h, order) in ladders.items():
    cell = glc.unit_cell([1])
    spins = [cell.add_site([0]) for _ in range(legs)]
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    for a, b in zip(spins, spins[1:]):
        model.add_exchange(a, b, [0], 1)
    if shape == "ring":
        model.add_exchange(spins[-1], spins[0], [0], 1)
    for a in spins:
        model.add_exchange(a, a, [1], 1)

    # The rungs are the unperturbed blocks. The leg exchange is multiplied by J/J'.
    calc = glc.local_product(model, blocks=[spins], order=order)
    calc.add_excitations()  # the lowest excitation of a rung
    # Antiferromagnetic legs put the lowest energy at k = π. GLC takes k in units of 2π.
    at_pi, = calc.run().band_branches([[1/2]])
    data[name] = {"h": h, "excitation": at_pi["branches"][0]["energy"]}

with open("result.json", "w") as f:
    json.dump(data, f)
