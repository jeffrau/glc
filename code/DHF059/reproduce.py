"""Matsushita, Gelfand and Ishii, J. Phys. Soc. Jpn. 66, 3648 (1997). Bilayer spin-1/2 magnet.

Square-lattice layers 1 and 2 with interlayer exchange 1, Eqs. (1.1) and (3.6):
    H = J1 Σ_<ij> S_{1,i}·S_{1,j} + J2 Σ_<ij> S_{2,i}·S_{2,j} + Σ_i S_{1,i}·S_{2,i},
    J1 = λ cos θ,  J2 = λ sin θ.
Expansion in λ about interlayer singlets through λ⁸, at θ = 0, where only layer 1 has
exchange within the layer. Two quantities at (π,π), both of which become critical where the
antiferromagnetic order starts:
    chi  susceptibility χ(π,π;π), to a staggered field that is opposite on the two layers
    gap  energy ε(π,π) of the triplet excitation
"""
import json
import glc

# The third vector only sets a scale perpendicular to the layers.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 3], dimension=2)
layer1, layer2 = cell.add_site([0, 0, 0]), cell.add_site([0, 0, 1])
model = glc.model(cell, spin=0.5)
model.add_exchange(layer1, layer2, [0, 0], 1)
for direction in [[1, 0], [0, 1]]:
    model.add_exchange(layer1, layer1, direction, 1)

Q = [0.5, 0.5]  # (π,π) in units of 2π

# The interlayer pairs are the unperturbed blocks. The other exchange is multiplied by λ.
response = glc.local_product(model, blocks=[[layer1, layer2]], order=8, symmetry=True)
response.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=Q)
chi = response.run(threads=8).static_response().susceptibility.coefficients

triplet = glc.local_product(model, blocks=[[layer1, layer2]], order=8, symmetry=True)
triplet.add_excitations()
band, = triplet.run(threads=8).band_branches([Q])[0]["branches"]

with open("result.json", "w") as f:
    json.dump({"chi": chi, "gap": band["energy"]}, f)
