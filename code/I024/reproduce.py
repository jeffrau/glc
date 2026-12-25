"""Singh, Phys. Rev. B 41, 4873 (1990), Eqs. (4)-(6), (14), (15) and (17).

Spin-1 antiferromagnet on the square lattice in a transverse field, Eq. (1),
    H = J Σ_<ij> Sᶻ_i Sᶻ_j + Jxy Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + H Σ_i Sˣ_i,  J = 1,
expanded in x = Jxy/J about the Néel state. Energy, sublattice magnetization and transverse
susceptibility, and the frequency moments of Raman scattering in the B1g geometry.
"""
import json
import glc
import glc.experimental as ex

data = {}

# Turning every spin of one sublattice by π about y changes the sign of Sˣ and Sᶻ there.
# The Néel state becomes a ferromagnet with one site per cell. The transverse field is
# taken along y, where it stays uniform.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites", symmetry=True)
calc.add_observable("M", glc.spin("z"))
result = calc.run(threads=8)
data["energy"] = result.energy.coefficients
data["M"] = result.expectation("M").coefficients

calc = glc.ising(model, axes=[[0, 0, 1]], order=7, algorithm="sites", symmetry=True)
calc.add_static_response(glc.spin("y"))
data["chi"] = calc.run(threads=8).static_response().susceptibility.coefficients

# Raman scattering, Eq. (11): H_R = Σ_i S_i·(S_{i+x} - S_{i+y}), here with both sublattices.
cell = glc.unit_cell([1, 1], [1, -1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
bonds = [cell.bond(a, b, shift) for shift in ([0, 0], [-1, -1], [0, -1], [-1, 0])]
model = glc.model(cell, spin=1)
model.add_exchange(bonds, 1)
H_R = glc.bond_operator(bonds, tensors=[1, 1, -1, -1])  # to the right, left, up and down

# Moments <0| H_R (H - E0)ᵖ H_R |0> for p = 0, 1 and 2. The first is the intensity I_T,
# and dividing by it gives ρ1 and ρ2, Eq. (13).
calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, -1]], order=5, algorithm="sites")
result = ex.frequency_moments(calc, {"H_R": H_R}, powers=[0, 1, 2], threads=8)
I_T, I_1, I_2 = [result.frequency_moment("H_R", p, momentum=[0, 0]) for p in (0, 1, 2)]
data["rho1"] = (I_1/I_T).coefficients
data["rho2"] = (I_2/I_T).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
