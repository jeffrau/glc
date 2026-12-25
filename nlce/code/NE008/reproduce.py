"""Gan and Hazzard, Phys. Rev. A 102, 013318 (2020), Fig. 3(c,f).

XXZ magnet on the square lattice without disorder, Eq. (9) with Pauli matrices and h_i = 0,
    H = -Σ_<ij> [J⊥ (σˣ_i σˣ_j + σʸ_i σʸ_j) + Jz σᶻ_i σᶻ_j],  J⊥ = 1 and Jz = 0.15.
All spins start along +x. <σˣ>(t) at one site, from numerical linked cluster expansions in
rectangles and in connected sets of sites. The time is in units of 1/J⊥.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# With S = σ/2 a coupling J between Pauli matrices is 4J between spins.
model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, -4, 0], [0, 0, -4*0.15]])
initial = glc.spin_product([1, 0, 0])

# Name, clusters, largest order n, times and tolerance.
# In rectangles, order n has the side lengths a + b = n + 2. The paper labels it by the mean
# length, so that n = 4, 5 and 6 are its orders 3, 3.5 and 4. The largest at n = 7 has 4 x 5
# spins and is needed at one time only.
# In connected sets of sites, order n has all sets of n sites. There are 36446 per site at
# n = 10, so that small errors add up. The tolerance is tighter there for that reason.
rectangles = glc.rectangles(ordering="arithmetic")
runs = [("clean", rectangles, 6, [i/100 for i in range(38)], 1e-12),  # Fig. 3(c), J⊥t <= 0.37
        ("sizes", rectangles, 7, [0.25], 1e-12),                      # Fig. 3(f)
        ("sites", glc.sites(), 10, [0.25], 1e-15)]                    # Fig. 3(f)

data = {}
for name, clusters, order, times, tolerance in runs:
    calc = glc.quench_nlce(model, initial=initial, times=times, expansion=clusters, order=order,
                           solver="krylov", tolerance=tolerance)
    calc.add_expectation("sigma_x", glc.spin([2, 0, 0]))
    result = calc.run(threads=8)
    # Per site, summed through each order.
    data[name] = {"t": times, "order": result.orders,
                  "sigma_x": result.expectation("sigma_x").values}

with open("result.json", "w") as f:
    json.dump(data, f)
