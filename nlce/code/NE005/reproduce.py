"""Mallayya and Rigol, Phys. Rev. E 95, 033302 (2017), Fig. 12 and Table I.

Hard-core bosons on a chain at half filling, Eq. (1) with t = V = 1,
    H = Σ_i { -t (b†_i b_{i+1} + h.c.) + V (n_i - 1/2)(n_{i+1} - 1/2)
              - t' (b†_i b_{i+2} + h.c.) + V' (n_i - 1/2)(n_{i+2} - 1/2) }.
As spins 1/2, b† = S⁺ and n = Sᶻ + 1/2, so a hop is b†_i b_j + h.c. = 2 (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j).

Numerical linked cluster expansions for the entropy S and the occupation m_0 of zero momentum,
per site. The site-based one (NLCE-S) takes every connected set of L sites, and the maximally
connected one (NLCE-M) only L consecutive sites. Both keep every bond within a cluster.
"""
import json
import glc

def chain(t2, V2):
    model = glc.model()
    a = model.add_spin(0.5)
    for distance, t, V in [(1, 1, 1), (2, t2, V2)]:
        model.add_exchange(a, a, [distance], [[-2*t, 0, 0], [0, -2*t, 0], [0, 0, V]])
    return model

# Panel of Fig. 12: quantity, t' = V', clusters, largest L. The temperatures are in the legend.
# The paper reaches L = 15 in NLCE-S and 18 in NLCE-M.
panels = {"a": ("S", 0.5, glc.sites(), 12), "b": ("S", 0.5, glc.rectangles(), 15),
          "c": ("m0", 1, glc.sites(), 12), "d": ("m0", 1, glc.rectangles(), 14)}
temperatures = {"S": [0.1, 0.31, 0.47, 0.62], "m0": [0.1, 0.62, 0.72, 1.09]}

data = {}
for panel, (quantity, t2, clusters, order) in panels.items():
    T = temperatures[quantity]
    calc = glc.nlce(chain(t2, t2), expansion=clusters, order=order, temperatures=T,
                    arithmetic="double")
    if quantity == "m0":
        calc.add_static_structure_factor({"X": glc.spin("x")}, momenta=[[0]])
    result = calc.run(threads=8)
    if quantity == "S":
        series = result.entropy().increments
    else:
        # Eq. (10) at k = 0 is m_0 = <S⁺S⁻>/N for the total spin of N sites. At half filling
        # that is <X² + Y²>/N = 2 <X²>/N, and <X> = 0.
        series = [[2*x for x in row] for row in result.variance("X", momentum=[0]).increments]
    # The contribution of all clusters with 1, 2, 3, ... sites.
    data[panel] = {"T": T, "increments": series}

# Table I: connected clusters of up to 17 sites, per site of the chain. GLC lists them here
# without solving them, and counts them again with mirror images taken as one.
plan = glc.nlce(chain(0.5, 0.5), expansion=glc.sites(), order=17, temperatures=[1]).plan(threads=8)
data["total"] = [order["translated"] for order in plan.orders]
data["distinct"] = [order["representatives"] for order in plan.orders]

with open("result.json", "w") as f:
    json.dump(data, f)
