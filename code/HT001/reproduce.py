"""Baker, Rushbrooke and Gilbert, Phys. Rev. 135, A1272 (1964), Eq. (3.5). Spin-1/2 chain.

    H = -(J/2) Σ_<ij> σ_i·σ_j - μH Σ_i σᶻ_i,  K = βJ/2,
with σ the Pauli matrices. Series in K for log Z per spin at zero field, through K²¹,
and for its coefficient of (βμH)², through K¹⁰.
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
# With J = 2, K is β and the exchange is -σ_i·σ_j = -4 S_i·S_j.
model.add_exchange(glc.neighbours(cell), -4)

calc = glc.high_temperature(model, order=21, arithmetic="rational")
log_Z = calc.run().log_partition()

# The order counts two powers of β that belong to the field,
# so 12 gives the coefficient of (βμH)² through K¹⁰.
calc = glc.high_temperature(model, order=12, arithmetic="rational")
calc.add_observable("Sz", glc.spin("z"))
chi = calc.run().susceptibility("Sz")

data = {"log Z": [str(c) for c in log_Z.coefficients],
        "chi": [str(c) for c in chi.coefficients]}
with open("result.json", "w") as f:
    json.dump(data, f)
