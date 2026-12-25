"""Tsuboi and Takahashi, J. Phys. Soc. Jpn. 74, 898 (2005), cond-mat/0412698. Perk-Schultz
chain with d colours, Eqs. (2.6) and (2.7). With E^{ab} = |a><b| and Δ = cosh η,

    H = J Σ_j [Δ Σ_a E^{aa}_j E^{aa}_{j+1} + Σ_{a≠b} (sign(a-b) sinh η E^{aa}_j E^{bb}_{j+1}
               + E^{ba}_j E^{ab}_{j+1})] - Σ_j Σ_a μ_a E^{aa}_j.
ln Z per site in powers of β, at fixed J, Δ and μ.
1. Two colours through β¹⁰. The sinh η term sums to zero along the chain, and with
   μ = (h, -h) this is the XXZ chain
       H = 2J Σ_j (Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1} + Δ Sᶻ_j Sᶻ_{j+1}) - 2h Σ_j Sᶻ_j,
   apart from the constant JΔ/2 per site, which is left out here. Eq. (4.2) of the
   preprint has the field term twice as large, but Table 1 has Q₁ = 2 cosh βh, as from Eq. (2.7).
2. Three to five colours through β³.
"""
import json
from fractions import Fraction
from math import cosh, sqrt
import numpy as np
import glc

data = {}
for Delta in ["0", "0.5", "1", "1.5", "-1"]:  # J = 1
    for h in ["0", "0.5", "1"]:
        model = glc.model(field=[0, 0, 2*Fraction(h)])
        site = model.add_spin(0.5)
        model.add_exchange(site, site, [1], [[2, 0, 0], [0, 2, 0], [0, 0, 2*Fraction(Delta)]])
        calc = glc.high_temperature(model, order=10, arithmetic="rational")
        data[f"{Delta},{h}"] = calc.run().log_partition().coefficients_text

# d, J, Δ, and μ₁ for the first colour. The other μ_a are zero.
chains = {
    "d3": (3, 1, 1.25, 0),
    "d4": (4, 1, 1.25, 0),
    "d5": (5, 1, 1.25, 0),
    # The parameters of Fig. 4. It also has η = iπ/3, where Δ = 1/2 and H is not Hermitian.
    # compare.py reaches that case from these four values of Δ.
    "eta=0": (4, 0.48, 1, 6.75),
    "eta=1": (4, 0.48, cosh(1), 6.75),
    "eta=1.5": (4, 0.48, cosh(1.5), 6.75),
    "Delta=2": (4, 0.48, 2, 6.75),
}
for name, (d, J, Delta, mu) in chains.items():
    one = np.eye(d)
    E = {(a, b): np.outer(one[a], one[b]).tolist() for a in range(d) for b in range(d)}
    model = glc.model()
    site = model.add_local((-mu*np.array(E[0, 0])).tolist(), {f"E{a}{b}": E[a, b] for a, b in E})
    sinh = sqrt(Delta**2 - 1)
    for a, b in E:
        diagonal = Delta if a == b else sinh if a > b else -sinh
        if diagonal:
            model.add_product(site, f"E{a}{a}", site, f"E{b}{b}", [1], J*diagonal)
        if a != b:
            model.add_product(site, f"E{b}{a}", site, f"E{a}{b}", [1], J)
    result = glc.high_temperature(model, order=3).run(threads=8)
    data[name] = {"J": J, "Delta": Delta, "log Z": result.log_partition(per="cell").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
