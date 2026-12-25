"""Pokhilko and Zgid, J. Phys. Chem. Lett. 14, 5777 (2023), Supporting Information, pp. S4–S13.

    H = J1 Σ_<ij> S_i·S_j + J2 Σ_<<ij>> S_i·S_j,  each pair counted once,
with first and second neighbours on the fcc lattice and spins 1/2 to 5/2. High-temperature
series for the uniform susceptibility and the heat capacity per spin. Eq. (1) of the paper has
the opposite sign of J1 and J2. Its printed coefficients belong to the sign used here.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

# The coefficient of βⁿ is a homogeneous polynomial in J1 and J2. One of degree n has n+1 terms,
# so a series to order n needs n+1 ratios J2/J1.
couplings = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (1, -2), (2, 1), (2, -1), (1, 3)]
orders = {0.5: 8, 1: 7, 1.5: 7, 2: 6, 2.5: 6}

data = []
for S, order in orders.items():
    for J1, J2 in couplings[:order+1]:
        # One shell alone reaches higher orders for spin 1/2.
        n = {(0.5, 1, 0): 9, (0.5, 0, 1): 11}.get((S, J1, J2), order)
        model = glc.model(cell, spin=S)
        if J1:
            model.add_exchange(glc.neighbours(cell), J1)
        if J2:
            model.add_exchange(glc.neighbours(cell, shell=2), J2)
        # Both shells at order 8 have 3.5 million clusters. The default limit is 100,000.
        calc = glc.high_temperature(model, order=n, symmetry=True,
                                    arithmetic="rational" if S == 0.5 else None,
                                    limits={"max_clusters": 5_000_000})
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run(threads=8)
        # Strings keep the exact fractions of spin 1/2. χ is known to β^(n-1) and C to βⁿ.
        data.append({"S": S, "J1": J1, "J2": J2,
                     "chi": [str(c) for c in result.susceptibility("Sz").coefficients],
                     "C": [str(c) for c in result.heat_capacity().coefficients]})

with open("result.json", "w") as f:
    json.dump(data, f)
