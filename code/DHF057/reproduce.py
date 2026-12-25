"""Cabra, Honecker and Pujol, Phys. Rev. B 58, 6241 (1998), Eqs. (4.1) and (4.3) to (4.10).

Spin-1/2 ladder with N legs in a magnetic field, Eq. (3.1),
    H = J' Σ_<i,j>,x S_i,x·S_j,x + J Σ_i,x [Δ Sᶻ_i,x Sᶻ_i,x+1 + ½ (S⁺_i,x S⁻_i,x+1 + h.c.)]
        - h Σ_i,x Sᶻ_i,x,
where i counts the legs and x the rungs. A rung is an open chain or a ring of N spins. Series
in J/J' about isolated rungs with J' = 1, for the ends of the magnetization plateaux.

On a plateau, a flip that raises Sᶻ costs hc - h, where hc is the upper end. A flip that lowers
Sᶻ costs h - hc, where hc is the lower end. On the plateau at zero magnetization hc is the gap.
"""
import json
import glc

# Legs, shape of the rung and highest power of J/J', then for each end a field in units of J'.
# The fields lie on the plateau, near the end, so that the wanted flip of a rung is the
# cheapest. They drop out of the plateau ends.
ladders = {
    "rung_xxz": (2, "open", 6, {"gap": 0.5}),
    "open3": (3, "open", 4, {"hc1": 0.25, "hc2": 1.25}),
    "tube4": (4, "ring", 4, {"gap": 0.4, "hc1": 1.2, "hc2": 1.8}),
    "open4": (4, "open", 2, {"gap": 0.4, "hc1": 0.9, "hc2": 1.5}),
}
data = []
for ladder, (legs, shape, order, ends) in ladders.items():
    for end, h in ends.items():
        # The coefficient of (J/J')ⁿ is a polynomial of degree n in Δ, so order + 1 values
        # of Δ determine it.
        anisotropies = [m - order//2 for m in range(order + 1)]
        excitation = []
        for Delta in anisotropies:
            cell = glc.unit_cell([1])
            spins = [cell.add_site([0]) for _ in range(legs)]
            model = glc.model(cell, spin=0.5, field=[0, 0, h])
            for a, b in zip(spins, spins[1:]):
                model.add_exchange(a, b, [0], 1)
            if shape == "ring":
                model.add_exchange(spins[-1], spins[0], [0], 1)
            for a in spins:
                model.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, Delta]])

            # The rungs are the unperturbed blocks. The leg exchange is multiplied by J/J'.
            calc = glc.local_product(model, blocks=[spins], order=order)
            calc.add_excitations()  # the lowest excitation of a rung
            # The lowest energy is at k = π, as the paper says for two legs.
            # GLC takes k in units of 2π.
            at_pi, = calc.run(threads=8).band_branches([[1/2]])
            excitation.append(at_pi["branches"][0]["energy"])
        data.append({"ladder": ladder, "end": end, "h": h, "Delta": anisotropies,
                     "excitation": excitation})

with open("result.json", "w") as f:
    json.dump(data, f)
