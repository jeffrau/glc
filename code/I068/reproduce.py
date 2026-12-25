"""Papanicolaou and Spathis, J. Phys.: Condens. Matter 1, 5555 (1989). Spin-1 chain, Eq. (1),

    H = A Σ_n (Sᶻ_n)² - J Σ_n (Sˣ_n Sˣ_{n+1} + Sʸ_n Sʸ_{n+1} + δ Sᶻ_n Sᶻ_{n+1}).
Expansion in 1/a = J/A about the state with Sᶻ = 0 on every site, in units A = 1. A site with
Sᶻ = +1 is an exciton and one with Sᶻ = -1 an antiexciton. Either costs A. Two calculations:
  one exciton    energy to third order, and weight in the Sˣ structure factor to second order
  two excitons   continuum and bound pairs to first order
"""
import json
import glc

Sx, Sy, Sz = glc.spin_components()
momenta = [[j/24] for j in range(13)]  # k/2π, for k from 0 to π

data = {"momenta": [q[0] for q in momenta]}
# Ferromagnet, antiferromagnet, the XY limit without bound pairs, and |δ| > 2 where a bound pair
# exists at every momentum.
for delta in [1, -1, 0, 3]:
    cell = glc.unit_cell([1])
    site = cell.add_site([0])
    model = glc.model(cell, spin=1)
    model.set_onsite(site, Sz**2)
    model.add_exchange(site, site, [1], [[-1, 0, 0], [0, -1, 0], [0, 0, -delta]])

    calc = glc.local_product(model, order=3)
    calc.add_excitations(momenta=momenta)
    calc.add_dynamical_structure_factor({"Sx": glc.spin("x")})
    exciton = calc.run()

    calc = glc.local_product(model, order=1)
    calc.add_two_particle()
    pairs = calc.run()

    # Bound or antibound pairs, at the momenta where they exist. The combination of an exciton
    # and an antiexciton that is odd when the two are exchanged stands alone. The even states
    # include two excitons and two antiexcitons, which have the same energy.
    odd = pairs.pair_bound_series(momenta, flavor_exchange="antisymmetric")
    even = pairs.pair_bound_series(momenta, flavor_exchange="symmetric")
    bound = []
    for q, a, b in zip(momenta, odd, even):
        if a.poles:
            opposite, = a.poles
            like, = [pole for pole in b.poles if pole.multiplicity == 2]
            bound.append({"k/2π": q[0], "opposite": opposite.energy.coefficients,
                          "like": like.energy.coefficients})

    data[delta] = {
        # Excitons and antiexcitons have the same energy, so there is one branch.
        "exciton": [point["branches"][0]["energy"] for point in exciton.band_branches(momenta)],
        "exciton weight": [exciton.one_particle_weight("Sx", momentum=q).coefficients
                           for q in momenta],
        # Lowest and highest first-order energy of two separate excitons. The first order does not
        # split the pairs at all for δ = 0 and k = π.
        "continuum": [point["shells"][0]["continuum"][0] for point in odd if point["shells"]],
        "bound": bound,
    }

with open("result.json", "w") as f:
    json.dump(data, f)
