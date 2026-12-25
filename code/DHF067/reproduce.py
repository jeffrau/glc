"""Gelfand, Phys. Rev. B 53, 11309 (1996). Spin-1/2 Heisenberg antiferromagnet on two square layers.

    H = J1 Σ_{a=1,2} Σ_<ij> S_{a,i}·S_{a,j} + J2 Σ_i S_{1,i}·S_{2,i},   J2 = 1,  λ = J1/J2.
Expansion in λ about interlayer dimers, through λ⁸, for the ground-state energy, the
hopping of one triplet and the susceptibility to a staggered field at Q = (π,π).
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# The two layers. Momenta lie in the plane, so both spins get the same position.
layer1, layer2 = cell.add_site([0, 0]), cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(layer1, layer2, [0, 0], 1)
for layer in (layer1, layer2):
    for direction in ([1, 0], [0, 1]):
        model.add_exchange(layer, layer, direction, 1)

# The exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
triplet = glc.local_product(model, blocks=[[layer1, layer2]], order=8, symmetry=True)
triplet.add_excitations()
result = triplet.run(threads=8)
# The three triplet states are equivalent. Keep the hopping of the first, by displacement.
hopping = [[x, y, [t.real for t in series]]
           for (i, j, (x, y, *_)), series in result.hopping.items() if i == j == 0]

# The staggered field alternates between neighbouring sites and between the layers.
response = glc.local_product(model, blocks=[[layer1, layer2]], order=8, symmetry=True)
response.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5, 0.5])
chi = response.run(threads=8).static_response().susceptibility.coefficients  # per spin

data = {"energy": result.energy.coefficients, "hopping": hopping, "chi": chi}
with open("result.json", "w") as f:
    json.dump(data, f)
