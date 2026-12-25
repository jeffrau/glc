"""Koga and Kawakami, Phys. Rev. B 61, 6133 (2000), cond-mat/9908289. Fig. 5 at α = 0.

Spin-1 antiferromagnet on the cubic lattice. The exchange along x alternates between 1 and α,
and along y and z it is J. At α = 0 this is a bilayer: two square lattices joined by dimers,
    H = Σ_i S_{1,i}·S_{2,i} + J Σ_<ij> (S_{1,i}·S_{1,j} + S_{2,i}·S_{2,j}).
Dimer expansion in J through fifth order of the staggered susceptibility and the triplet gap.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
layer1, layer2 = cell.add_site([0, 0]), cell.add_site([0, 0])
model = glc.model(cell, spin=1)
model.add_exchange(layer1, layer2, [0, 0], 1)
for layer in (layer1, layer2):
    model.add_exchange(layer, layer, [1, 0], 1)  # GLC multiplies these by the
    model.add_exchange(layer, layer, [0, 1], 1)  # expansion parameter, J.

# The Néel order alternates in the plane and between the layers.
Q = [1/2, 1/2]  # (π, π), in units of 2π
calc = glc.local_product(model, blocks=[[layer1, layer2]], order=5)
calc.add_excitations()
calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=Q)
result = calc.run()

triplet, = result.branches(Q)
data = {"chi": result.static_response().susceptibility.coefficients,
        "gap": triplet.energy.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
