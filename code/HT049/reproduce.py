"""Dekeyser, Guttmann, Rogiers and Van Hoovels, Physica A 95, 339 (1979). Spin-S XY model, fcc.

Eq. (1) of the paper is
    H/kT = -K/(S(S+1)) Σ_<ij> (S⁺_i S⁻_j + S⁻_i S⁺_j) = -2K/(S(S+1)) Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j).
Here H = -Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j), and compare.py changes β to K.
High-temperature series for ln Z per spin. The paper goes to order 10 for every S.
"""
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

# Larger spins cost more, so their series stop earlier.
orders = {1/2: 10, 1: 10, 3/2: 9, 2: 9, 3: 8, 4: 7, 6: 6, 8: 6}

data = {}
for S, order in orders.items():
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, -1, 0], [0, 0, 0]])
    # Order 10 has more than twenty million clusters. The default limit is 100,000.
    # The four threads share 12 GiB. For spin 3 each of them needs about 2.5 GiB.
    calc = glc.high_temperature(model, order=order, symmetry=True,
                                limits={"max_clusters": 25_000_000,
                                        "max_local_workspace_bytes": 12*1024**3})
    data[f"fcc_xy_{round(2*S)}"] = calc.run(threads=4).log_partition().coefficients  # labelled by 2S

with open("result.json", "w") as f:
    json.dump(data, f)
