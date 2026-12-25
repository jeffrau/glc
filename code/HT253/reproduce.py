"""Tsuboi, cond-mat/0510458 (2005). Perk-Schultz chain for sl(r+1|s+1), Eq. (2.6).

A site has r+1 states a with p(a) = 0 and s+1 states with p(a) = 1. With E^{ab} = |a><b| and
Δ = cosh η,
    H = J Σ_j [Δ Σ_a (-1)^p(a) E^{aa}_j E^{aa}_{j+1}
               + Σ_{a≠b} (sign(a-b) sinh η E^{aa}_j E^{bb}_{j+1}
                          + (-1)^(p(a)p(b)) E^{ba}_j E^{ab}_{j+1})].
All chemical potentials are zero. ln Z per site in powers of β, with J = 1.
"""
import json
from math import sqrt
import numpy as np
import glc

# r+1, s+1, Δ and the highest order. The paper prints b_n through order 5 and the specific heat
# at Δ = 1 through order 34 or more. The lower orders are calculated here: each further order
# needs one more site, and so matrices r+s+2 times as large.
chains = {
    "3|0a": (3, 0, 1.25, 5), "2|1a": (2, 1, 1.25, 5),
    "3|0": (3, 0, 1, 7), "2|1": (2, 1, 1, 7),
    "4|0": (4, 0, 1, 5), "3|1": (3, 1, 1, 5), "2|2": (2, 2, 1, 5),
    "5|0": (5, 0, 1, 4), "4|1": (4, 1, 1, 4), "3|2": (3, 2, 1, 4),
}
data = {}
for name, (even, odd, Delta, order) in chains.items():
    d = even + odd
    p = [0]*even + [1]*odd
    one = np.eye(d)
    E = {(a, b): np.outer(one[a], one[b]).tolist() for a in range(d) for b in range(d)}
    model = glc.model()
    site = model.add_local(np.zeros((d, d)).tolist(), {f"E{a}{b}": E[a, b] for a, b in E})
    sinh = sqrt(Delta**2 - 1)
    for a, b in E:
        diagonal = (-1)**p[a]*Delta if a == b else sinh if a > b else -sinh
        if diagonal:
            model.add_product(site, f"E{a}{a}", site, f"E{b}{b}", [1], diagonal)
        if a != b:
            model.add_product(site, f"E{b}{a}", site, f"E{a}{b}", [1], (-1)**(p[a]*p[b]))
    result = glc.high_temperature(model, order=order).run(threads=8)
    data[name] = {"Delta": Delta, "log Z": result.log_partition(per="cell").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
