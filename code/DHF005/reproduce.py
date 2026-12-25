"""Gelfand, Zheng, Hamer and Oitmaa, Phys. Rev. B 57, 392 (1998), cond-mat/9705201.

Spin-S Heisenberg antiferromagnet on two square layers α = 1, 2, one above the other,
    H = J1 Σ_α Σ_<ij> S_{α,i}·S_{α,j} + J2 Σ_i S_{1,i}·S_{2,i}.
Expansion in λ = J1/J2 about isolated interlayer dimers, with J2 = 1: ground-state energy,
triplet gap at (π, π) and antiferromagnetic susceptibility, for S = 1/2 to 4.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
top, bottom = cell.add_site([0, 0]), cell.add_site([0, 0])

data = {}
for twice_S in range(1, 9):
    model = glc.model(cell, spin=twice_S/2)
    model.add_exchange(top, bottom, [0, 0], 1)
    for shift in [[1, 0], [0, 1]]:
        for site in (top, bottom):
            model.add_exchange(site, site, shift, 1)

    # Table I goes to order 9 for S = 1 and to order 7 or less for S = 2, 3 and 4.
    # The polynomials of the appendix stop at order 7.
    calc = glc.local_product(model, blocks=[[top, bottom]], order=9 if twice_S == 2 else 7)
    calc.add_excitations()
    # The field alternates between the layers and, with k = (π, π), within each layer.
    calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[1/2, 1/2])
    result = calc.run(threads=8)

    triplet, = result.branches([1/2, 1/2])
    data[f"dimer_bilayer_{twice_S}"] = {
        "energy": result.energy.coefficients,
        "gap": triplet.energy.coefficients,
        "chi": result.static_response().susceptibility.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
