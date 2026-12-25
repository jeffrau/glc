"""Honecker, Phys. Rev. B 59, 6790 (1999). Magnetization plateaus of polymerized spin-1/2 chains.

    H = Σ_x J_x S_x·S_{x+1} - h Σ_x Sᶻ_x,  J_x = J′ on every pth bond and J on the others.
A plateau ends where the lowest excitation above it reaches zero energy. That energy is
expanded from two limits:
  p2, p3, p4  in J′/J about decoupled clusters of p spins, in units of J
  inv3, inv4  in J/J′ about decoupled pairs of spins, in units of J′. Each period also has
              p - 2 free spins, which a small field polarizes.
"""
import json
import glc

# For each edge, a field h on the plateau from which it is the nearer edge at zeroth order. The
# gap at p = 2 and p = 4 is the upper edge of the plateau without magnetization.
cases = {  # spins in the period, spins in the cluster, order, fields
    "p2": (2, 2, 10, {"gap": 0}),
    "p3": (3, 3, 5, {"lower": 1/2, "upper": 1}),
    "p4": (4, 4, 2, {"gap": 0, "lower": 7/8, "upper": 3/2}),
    "inv3": (3, 2, 11, {"lower": 1/4, "upper": 3/4}),
    "inv4": (4, 2, 11, {"lower": 1/4, "upper": 3/4}),
}
data = {}
for name, (p, cluster, order, fields) in cases.items():
    data[name] = {}
    for edge, h in fields.items():
        cell = glc.unit_cell([1])
        spins = [cell.add_site([i/p]) for i in range(p)]
        model = glc.model(cell, spin=0.5, field=[0, 0, h])
        model.add_exchange(glc.neighbours(cell), 1)
        # Exchange inside the cluster is the unperturbed part. All other bonds are multiplied
        # by the small ratio.
        blocks = [spins[:cluster]] + [[spin] for spin in spins[cluster:]]
        calc = glc.local_product(model, blocks=blocks, order=order)
        calc.add_excitations()
        # The lowest excitation has k = 0 for even p and k = π per period for odd p, Eq. (4).
        k = 1/2 if p % 2 else 0  # units of 2π
        lowest = calc.run(threads=8).branches([k])[0]
        data[name][edge] = {"h": h, "excitation": lowest.energy.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
