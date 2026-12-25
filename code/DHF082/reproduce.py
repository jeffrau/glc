"""Kitaev, Ann. Phys. 321, 2 (2006), Sec. 5.1. Honeycomb model with strong z-links, Eq. (4),

    H = -Jx Σ_x-links σˣ_j σˣ_k - Jy Σ_y-links σʸ_j σʸ_k - Jz Σ_z-links σᶻ_j σᶻ_k.
For fixed fluxes w_p = ±1 through the hexagons this is a free-fermion problem. Without flux the
fermion energies are ε(q) = |f(q)|, Eq. (32), with
    f(q) = 2 (Jx exp(iq·n1) + Jy exp(iq·n2) + Jz).
Expanded in Jx and Jy about isolated z-links through fourth order, with every w_p = 1 and with
every w_p = -1.
"""
import json
import glc

# A particle hopping between the two sublattices with amplitudes 2Jx, 2Jy and 2Jz has the
# energies ±ε. Here the particle is a flipped spin in a ferromagnetic state. The exchange
# t (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) moves it with amplitude t/2.
def hopping(amplitude):
    t = 2*amplitude
    return [[t, 0, 0], [0, t, 0], [0, 0, 0]]

h = 8  # A field large enough to align the spins. It adds h to the energy of a flip.
Jz = 1

data = {}
# Reversing the x-links in every second row puts w_p = -1 on every hexagon.
for sector, x_signs in [("w=1", [1]), ("w=-1", [1, -1])]:
    data[sector] = {}
    for ratio in [0.5, 1]:  # Jx = λ and Jy = ratio × λ.
        rows = len(x_signs)
        cell = glc.unit_cell([1, 0], [0, rows])  # along n1 and n2
        links = [[cell.add_site([0, j]), cell.add_site([0.25, j])] for j in range(rows)]
        model = glc.model(cell, spin=0.5, field=[0, 0, h])
        for j, (even, odd) in enumerate(links):
            model.add_exchange(even, odd, [0, 0], hopping(2*Jz))
            model.add_exchange(even, odd, [1, 0], hopping(2*x_signs[j]))
            next_odd = links[(j+1) % rows][1]
            model.add_exchange(even, next_odd, [0, (j+1)//rows], hopping(2*ratio))

        # The z-links are the unperturbed blocks. The rest is multiplied by λ.
        calc = glc.local_product(model, blocks=links, order=4)
        calc.add_excitations()  # the lower band of one flip, with energies h - ε
        flips = calc.run().hopping
        # The amplitude for a flip to stay in place is the band energy averaged over momentum.
        mean = [sum(flips[j, j, (0, 0, 0)][n].real for j in range(rows))/rows for n in range(5)]
        data[sector][ratio] = [(h if n == 0 else 0) - e for n, e in enumerate(mean)]  # ε

with open("result.json", "w") as f:
    json.dump(data, f)
