"""Singh and Huse, Phys. Rev. B 40, 7247 (1989), Eqs. (11) and (12).

Spin-1/2 antiferromagnet on the square lattice with J = 1,
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + x (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  x = J⊥/J∥,
expanded in x about the Néel state. Stiffness ρs and transverse susceptibility χ⊥.

For the stiffness, turn the axes of the spins about y by an angle θ per lattice spacing
along one direction, here x (the paper uses y). At first order each bond along it gains
    θ (Sˣ_i Sᶻ_{i+1} - Sᶻ_i Sˣ_{i+1}),  not multiplied by x, Eq. (10).
GLC gives the second derivative with respect to θ of the energy per site. The term of
order θ² is an expectation value at θ = 0, which compare.py takes from the energy.
"""
import json
import glc

cell = glc.unit_cell([1, 1], [1, -1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
along_x = [cell.bond(a, b, [0, 0]), cell.bond(b, a, [1, 1])]  # both point along +x

def expansion():
    return glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=7, algorithm="sites", symmetry=True)

calc = expansion()
calc.add_static_response(glc.bond_operator(along_x, [[0, 0, 1], [0, 0, 0], [-1, 0, 0]]), kind="twist")
result = calc.run()
twist = result.static_response().stiffness

calc = expansion()
calc.add_static_response(glc.spin("x"))
chi = calc.run().static_response().susceptibility

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients, "twist": twist.coefficients,
               "chi": chi.coefficients}, f)
