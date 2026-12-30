"""Oitmaa, Singh and Zheng, Phys. Rev. B 54, 1009 (1996), cond-mat/9602055, Tables I-IV and Eq. (14).

Spin-1/2 Heisenberg ladder with n_l legs, Eq. (1),
    H = J∥ Σ_{i,l} S_{l,i}·S_{l,i+1} + J⊥ Σ_{i,l} S_{l,i}·S_{l+1,i},  y = J⊥/J∥.
Three expansions:
    Tables I and II      in x about the ordered state, where x multiplies the exchange of Sˣ
                         and Sʸ. J∥ = 1, y = 1 and -1, two and three legs.
    Eq. (14), Table III  in 1/y about isolated singlet rungs. J⊥ = 1, two legs.
    Table IV             in β. J∥ = J⊥ = 1, two and three legs.
"""
import json
import glc

data = {}

# Tables I and II. For each number of legs and y, the highest order of E and M, of χ∥ and of χ⊥.
# The paper has more terms for two legs: χ∥ to 16 for y = -1, and χ⊥ to 15.
orders = {(2, -1): (16, 14, 13), (2, 1): (16, 16, 13), (3, -1): (12, 12, 11), (3, 1): (12, 12, 11)}

for (legs, y), (order_M, order_parallel, order_perp) in orders.items():
    # The cell has two rungs. Neighbours along a leg are antiparallel. Neighbours on a rung
    # are antiparallel for y = 1 and parallel for y = -1.
    cell = glc.unit_cell([1])
    rungs = [[cell.add_site([0]) for _ in range(legs)] for _ in range(2)]
    model = glc.model(cell, spin=0.5)
    for a, b in zip(*rungs):
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(b, a, [1], 1)
    for rung in rungs:
        for a, b in zip(rung, rung[1:]):
            model.add_exchange(a, b, [0], y)
    signs = [(-1)**i * (-y)**l for i in range(2) for l in range(legs)]

    def expansion(order):
        # Counting clusters by their sites gives far fewer than by their bonds, the default here. The
        # highest orders of χ∥ still have more than 100,000 clusters.
        return glc.ising(model, axes=[[0, 0, s] for s in signs], order=order,
                         algorithm="sites", limits={"max_clusters": 1_500_000})

    ordered = glc.spin("z", weights=signs)  # Sᶻ along the ordered moment
    calc = expansion(order_M)
    calc.add_observable("M", ordered)
    result = calc.run(threads=8)
    series = {"energy": result.energy.coefficients, "M": result.expectation("M").coefficients}

    # χ∥ is the response to a field on M, and χ⊥ to a uniform field along x.
    for name, field, order in [("chi_parallel", ordered, order_parallel),
                               ("chi_perp", glc.spin("x"), order_perp)]:
        calc = expansion(order)
        calc.add_static_response(field)
        series[name] = calc.run(threads=8).static_response().susceptibility.coefficients
    data[f"{legs} legs · y = {y:+d}"] = series

def ladder(legs):
    """Ladder with J∥ = J⊥ = 1 and one rung per cell. The legs are drawn one lattice constant apart."""
    cell = glc.unit_cell([1, 0], [0, legs], dimension=1)
    rung = [cell.add_site([0, l]) for l in range(legs)]
    model = glc.model(cell, spin=0.5)
    for site in rung:
        model.add_exchange(site, site, [1], 1)
    for a, b in zip(rung, rung[1:]):
        model.add_exchange(a, b, [0], 1)
    return model, rung

# Eq. (14) and Table III. The exchange along the legs is multiplied by 1/y. The energy goes to
# order 9 and the triplet to order 8.
model, rung = ladder(2)
calc = glc.local_product(model, blocks=[rung], order=9)
calc.add_excitations()
result = calc.run()
# Amplitude for a triplet to move by m rungs. The three triplets are equivalent.
hopping = [[c.real for c in result.hopping[0, 0, (m, 0, 0)]] for m in range(9)]
data["Two legs · strong rungs"] = {"energy": result.energy.coefficients, "hopping": hopping}

# Table IV. The order counts two powers of β for the field, so χ stops at β^(order-1).
# The paper has χ to β¹⁵ and C to β¹⁴.
for legs, order in [(2, 14), (3, 13)]:
    model, _ = ladder(legs)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=order, symmetry=True, limits={"max_clusters": 7_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    data[f"{legs} legs · y = +1"].update(chi=result.susceptibility("Sz").coefficients,
                                         C=result.heat_capacity().coefficients)

with open("result.json", "w") as f:
    json.dump(data, f)
