"""Singh, Gelfand and Huse, Phys. Rev. Lett. 61, 2484 (1988). Dimerized square lattice.

Spin-1/2 antiferromagnet H = H0 + λ H1 with nearest-neighbour exchange J = 1. H0 holds the
exchange inside the dimers of Fig. 1, H1 all the rest. The dimers lie along x. In arrangement
A they are stacked in columns, in B each row is shifted by one lattice spacing.

Expansion in λ about dimer singlets, through λ⁶ for A and λ⁵ for B, of the ground-state energy
and of three quantities at the antiferromagnetic wave vector (π,π), Eq. (1).
"""
import json
import glc

data = {}
for name, shift, order in [("A", 0, 6), ("B", 1, 5)]:
    cell = glc.unit_cell([2, 0], [shift, 1], coordinates="cartesian")
    left, right = cell.add_site([0, 0]), cell.add_site([1, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    Q = [1, (1 + shift)/2]  # (π,π)·a/2π for the two lattice vectors a

    # Energy and equal-time correlations of Sᶻ.
    calc = glc.local_product(model, blocks=[[left, right]], order=order, symmetry=True)
    calc.add_static_structure_factor({"Sz": glc.spin("z")}, momenta=[Q])
    ground = calc.run()

    # Susceptibility to a staggered field. Q gives its sign from cell to cell and the weights
    # give the sign inside a dimer.
    calc = glc.local_product(model, blocks=[[left, right]], order=order, symmetry=True)
    calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=Q)
    response = calc.run().static_response()

    # All per spin.
    data[name] = {
        "energy": ground.energy.coefficients,
        "structure": ground.variance("Sz", momentum=Q).coefficients,
        "length2": ground.correlation_length_squared("Sz", momentum=Q).coefficients,
        "chi": response.susceptibility.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
