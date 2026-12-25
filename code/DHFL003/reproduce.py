"""Yamanaka, Hatsugai and Kohmoto, Phys. Rev. B 50, 559 (1994). Ashkin-Teller chain at λ = 0.

Eq. (1.3) for four-state angles θ_j with conjugate p_j is there
    ℋ = Σ_j 2 (1 - cos p_j) - 2β Σ_j cos(θ_j - θ_{j+1}).
With two Ising spins σ_j and τ_j in place of θ_j, and without the constant,
    H = -Σ_j (σˣ_j + τˣ_j) - β Σ_j (σᶻ_j σᶻ_{j+1} + τᶻ_j τᶻ_{j+1}),
two separate Ising chains in a transverse field. The paper expands in β about β = 0 and measures
disorder operators, products over all sites k > j. The dual of H is
    H = -Σ_j (σᶻ_j σᶻ_{j+1} + τᶻ_j τᶻ_{j+1}) - β Σ_j (σˣ_j + τˣ_j),
and there these operators are plain magnetizations,
    polarization  O_2, the product of exp(2i p_k), becomes σᶻ τᶻ,
    spin          O_±, the product of exp(±i p_k), becomes a sum of σᶻ and τᶻ. The chains are
                  independent, so σᶻ alone has the same exponents.
The paper prints cos p_k in O_±. We read it as exp(±i p_k), the dual of its exp(±iθ_j).
Magnetization and susceptibility of both, through β¹⁴. Odd powers vanish. The paper has 15 terms
for the susceptibility.
"""
import json
import glc

# With S = σ/2 the exchange is -4 and the field 2β.
cell = glc.unit_cell([1])
sigma, tau = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[2, 0, 0])
for spin in (sigma, tau):
    model.add_exchange(spin, spin, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
# The product σᶻ τᶻ acts on a bond, so the model needs one there. Its exchange is zero.
rung = cell.bond(sigma, tau, [0])
model.add_exchange(rung, 0)

probes = {"spin": glc.spin([0, 0, 2], site=sigma),
          "polarization": glc.bond_operator([rung], [[0, 0, 0], [0, 0, 0], [0, 0, 4]])}
data = {}
for name, probe in probes.items():
    calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, 1]], order=14, algorithm="sites")
    calc.add_static_response(probe)
    response = calc.run().static_response(per="cell")
    data[name] = {"chi": response.susceptibility.coefficients,
                  "moment": response.energy_derivative.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
