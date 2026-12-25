"""Walker, Phys. Rev. 116, 1089 (1959), Eqs. (5)-(7). Anisotropic antiferromagnetic chain.

Spin 1/2, with
    H = 2J Σ_i [Sᶻ_i Sᶻ_i+1 + β (Sˣ_i Sˣ_i+1 + Sʸ_i Sʸ_i+1)].
Ground-state energy, nearest-neighbour correlation and staggered moment in powers of β about the
Néel state. Units 2J = 1.
"""
import json
import glc

cell = glc.unit_cell([2])
cell.add_site([0])
cell.add_site([1])
bonds = glc.neighbours(cell)
model = glc.model(cell, spin=0.5)
model.add_exchange(bonds, 1)

def expansion(order):
    return glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=order, arithmetic="rational")

data = {}

# The paper prints the energy and the correlation through β¹⁴ and the moment through β⁶.
calc = expansion(14)
calc.add_observable("zz", glc.bond_operator(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, 1]]))
result = calc.run()
data["E"] = result.energy.coefficients_text
data["zz"] = result.expectation("zz").coefficients_text  # per site, so for one bond

calc = expansion(6)
calc.add_observable("M", glc.spin("z", weights=[1, -1]))
data["M"] = calc.run().expectation("M").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
