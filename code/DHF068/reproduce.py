"""Hida, J. Phys. Soc. Jpn. 61, 1013 (1992). Heisenberg model on two square layers, S = 1/2.

    H = J Σ_<ij> (S_{A,i}·S_{A,j} + S_{B,i}·S_{B,j}) + J' Σ_i S_{A,i}·S_{B,i}.      (1.1)
A and B are the layers. Expansion in J/J' about interlayer dimers through sixth order, with
J' = 1, for the staggered susceptibility, the structure factor of one layer at (π,π) and
its correlation length.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
# The two layers. Only distances within a layer enter, so both spins get the same position.
A, B = cell.add_site([0, 0]), cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(A, B, [0, 0], 1)
for layer in (A, B):
    for direction in ([1, 0], [0, 1]):
        model.add_exchange(layer, layer, direction, 1)

Q = [0.5, 0.5]  # (π,π) in units of 2π

# The exchange inside a dimer is the unperturbed part. The rest is multiplied by J/J'.
# Staggered field, Eq. (2.2). It is opposite on the two layers.
response = glc.local_product(model, blocks=[[A, B]], order=6, symmetry=True)
response.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=Q)
chi = response.run().static_response(per="cell").susceptibility  # per dimer

# Equal-time correlations of Sᶻ within layer A.
equal_time = glc.local_product(model, blocks=[[A, B]], order=6, symmetry=True)
equal_time.add_static_structure_factor({"Sz_A": glc.spin("z", weights=[1, 0])}, momenta=[Q])
result = equal_time.run()
S = result.variance("Sz_A", momentum=Q, per="cell")
xi2 = result.correlation_length_squared("Sz_A", momentum=Q)

data = {"chi": chi.coefficients, "S": S.coefficients, "xi2": xi2.coefficients}
with open("result.json", "w") as f:
    json.dump(data, f)
