"""Singh and Chakravarty, Phys. Rev. B 36, 546 (1987), Eqs. (2.1)-(2.4a). Ising spin glass.

    -βH = Σ_<ij> J_ij S_i S_j,  S = ±1,
on the simple cubic lattice, where J_ij is J or -J at random (a factor β is included in J). The
Edwards-Anderson susceptibility is χ_EA = Σ_j [<S_0 S_j>²], and [...] averages over the signs.
Series in J through J⁶. The paper goes to J¹⁴.

In that average each term is a product of signs along a path from 0 to j and back. With random
signs only the terms that use every bond an even number of times survive. The others contain a
closed loop of 4 or 6 bonds at these orders. Sixteen periodic patterns of signs already average
to zero around each such loop, so their mean is the exact average through J⁶.
"""
import json
from itertools import product
import numpy as np
import glc

cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 2])
corners = list(product((0, 1), repeat=3))
site = {r: cell.add_site(r) for r in corners}
spins = {str(j): glc.spin("z", weights=[int(i == j) for i in range(8)]) for j in range(8)}

data = []
for a, b, c, d in product((0, 1), repeat=4):
    model = glc.model(cell, spin=glc.classical_ising())
    for x, y, z in corners:
        # Bonds from (x, y, z) along x, y and z, each with the power of -1 that is its sign. With
        # a, b or c alone every square in the xy, yz or zx planes is frustrated. With d alone
        # every second square is.
        bonds = [((x+1, y, z), a*y + d*x*(y+z)),
                 ((x, y+1, z), b*z + d*y*(z+x)),
                 ((x, y, z+1), c*x + d*z*(x+y))]
        for end, power in bonds:
            # Signs repeat with period two, so the end of a bond may lie in the next cell.
            model.add_exchange(site[x, y, z], site[tuple(r % 2 for r in end)],
                               [r//2 for r in end], -(-1)**power)

    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=5, limits={"max_clusters": 1_000_000})
    calc.add_static_structure_factor(spins)
    result = calc.run(threads=8)

    # Σ_j <S_0 S_j>² through J⁶. A correlation between different sites starts at J¹, so its terms
    # through J⁵ are enough.
    total = np.zeros(7)
    for j in spins:
        for series in result.connected_correlations("0", j).values():
            series = np.real(series)
            total += np.convolve(series, series)[:7]
    data.append(total.tolist())

with open("result.json", "w") as f:
    json.dump(data, f)
