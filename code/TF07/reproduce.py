"""Elliott, Pfeuty and Wood, Phys. Rev. Lett. 25, 443 (1970), Table I.

Eq. (1), the Ising model in a transverse field with spin ½,
    H = -Γ Σ_i Sˣ_i - ½ Σ_ij J_ij Sᶻ_i Sᶻ_j,
for nearest neighbours of the square (d = 2) and simple cubic (d = 3) lattices at zero
temperature. J(0) = Σ_j J_ij = 2dJ is set to one. Table I comes from three series:
  <Sᶻ>                       in Γ/J(0) through the fourth term, which is (Γ/J(0))⁶
  G = Σ_n <Sᶻ_i Sᶻ_(i+n)>    in J(0)/Γ through the fifth term, which is (J(0)/Γ)⁴
  ω₀, the lowest excitation  in J(0)/Γ through the fifth term
"""
import json
import numpy as np
import glc

data = {}
for d in (2, 3):
    cell = glc.unit_cell(*np.eye(d))
    cell.add_site([0]*d)
    # Each calculation expands in one term of H, so both Γ and J(0) are one.
    model = glc.model(cell, spin=0.5, field=[1, 0, 0])
    model.add_exchange(glc.neighbours(cell), np.diag([0, 0, -1/(2*d)]))

    calc = glc.ising(model, axes=[[0, 0, 1]], order=6, algorithm="sites", symmetry=True)
    calc.add_observable("Sz", glc.spin("z"))
    moment = calc.run().expectation("Sz").coefficients

    calc = glc.high_field(model, order=4)
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    calc.add_excitations()
    result = calc.run()
    data[d] = {"Sz": moment,
               "G": result.variance("Sz", momentum=[0]*d).coefficients,
               # The excitation energy is lowest at zero momentum.
               "gap": result.band_series([0]*d).coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
