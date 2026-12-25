"""Honecker, J. Phys.: Condens. Matter 11, 4697 (1999), cond-mat/9902163. Eqs. (3.1) to (3.7).

Spin-1/2 XXZ antiferromagnets, Eq. (1.1), each bond counted once,
    H = J Σ_<xy> [Δ Sᶻ_x Sᶻ_y + (S⁺_x S⁻_y + S⁻_x S⁺_y)/2] - h Σ_x Sᶻ_x.
Expansion in 1/Δ about the Ising limit through fourth order, one order for each power printed:
    square and honeycomb   one spin flipped in the Néel state at h = 0
    triangular             the state with magnetization 1/3 (two sublattices up, one down), its
                           energy, and one more spin flipped up or down
Energies are in units of JΔ.
"""
import json
from math import sqrt
import glc

def flips(cell, axes, h=0):
    """The Ising expansion of H/(JΔ). GLC multiplies the transverse exchange by 1/Δ."""
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.ising(model, axes=axes, order=4, algorithm="sites")
    calc.add_excitations()
    return calc.run()

up, down = [0, 0, 1], [0, 0, -1]
data = {}

square = glc.unit_cell([1, 1], [1, -1])
honeycomb = glc.unit_cell([3/2, sqrt(3)/2], [3/2, -sqrt(3)/2])
for name, cell in {"neel_square_sites": square, "neel_honeycomb": honeycomb}.items():
    cell.add_site([0, 0])
    cell.add_site([1, 0])
    # Flips on the two sublattices have the same energy.
    branch, = flips(cell, [up, down]).branches([0, 0])
    data[name] = branch.energy.coefficients

# The paper's kx and ky belong to lattice vectors a1 and a2 at 120°, so that a1 + a2 is also a
# neighbour. A site n1 a1 + n2 a2 is on sublattice n1 + n2 modulo 3. The third one points down.
a1, a2 = (1, 0), (-1/2, sqrt(3)/2)
cell = glc.unit_cell([a1[0] - a2[0], a1[1] - a2[1]], [a1[0] + 2*a2[0], a1[1] + 2*a2[1]])
for n in range(3):
    cell.add_site([n*a1[0], n*a1[1]])
h = 1  # In the Ising limit this state is stable for 0 < h < 3. The field only shifts the energies.
plateau = flips(cell, [up, up, down], h)

# Γ and seven other momenta (kx, ky)/2π, where the paper's dispersions are evaluated.
momenta = [(0, 0), (1/12, -1/12), (1/6, -1/6), (1/12, 1/12), (1/6, 1/12), (1/8, -1/6),
           (1/4, 0), (1/3, 1/3)]
data["uud_layer"] = {"h": h, "energy": plateau.energy.coefficients, "hole": {}, "particle": {}}
for kx, ky in momenta:
    # Two branches with an up spin flipped, near energy h, and one with the down spin flipped,
    # near 3 - h. Keep the lower one of the two.
    bands = plateau.branches([kx - ky, kx + 2*ky])
    bands = sorted((band.energy.coefficients for band in bands))
    data["uud_layer"]["hole"][f"{kx},{ky}"] = bands[0]
    data["uud_layer"]["particle"][f"{kx},{ky}"] = bands[-1]

with open("result.json", "w") as f:
    json.dump(data, f)
