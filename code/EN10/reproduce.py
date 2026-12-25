"""Devakul and Singh, Phys. Rev. B 90, 064424 (2014). Spin-1/2 bilayer on the square lattice.

Eq. (1) with isotropic exchange, λ = 1,
    H = Σ_rungs S_i·S_j + α Σ_<<ik>> S_i·S_k,
where a rung joins the two layers and <<ik>> are nearest neighbours within a layer.
Series in α about singlets on the rungs, through the paper's order, 11, for
    s_2, the second Rényi entropy per unit length of a straight cut through both layers,
    χ, the susceptibility to a field along z that alternates between neighbours and layers.
"""
import json
import glc
import glc.experimental as ex

square = glc.unit_cell([1, 0], [0, 1])
top, bottom = square.add_site([0, 0]), square.add_site([0, 0])
model = glc.model(square, spin=0.5)
model.add_exchange(square.bond(top, bottom, [0, 0]), 1)
for layer in (top, bottom):
    for direction in ([1, 0], [0, 1]):
        model.add_exchange(square.bond(layer, layer, direction), 1)
# Exchange inside a rung is the unperturbed part. The rest is multiplied by α.
rungs = [[top, bottom]]

calc = glc.local_product(model, blocks=rungs, order=11)
# The plane x = 1/2 lies between two columns of rungs.
entropy = ex.renyi_entropy(calc, planes=[([1, 0], 0.5)], indices=[2], threads=8)

# "inverse_response" expands the inverse of the response, to which fewer clusters contribute.
calc = glc.local_product(model, blocks=rungs, order=11, algorithm="inverse_response")
# Opposite signs on the two layers, and wavevector (π, π) in units of 2π.
calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5, 0.5])
response = calc.run(threads=8).static_response()

data = {"s2": entropy.series(2).coefficients, "chi": response.susceptibility.coefficients}
with open("result.json", "w") as f:
    json.dump(data, f)
