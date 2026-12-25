"""Wang and Lee, Phys. Rev. Lett. 38, 912 (1977), Eq. (6) and the coefficients on p. 914.

Easy-axis ferromagnet of spins 1 on the simple, body-centred and face-centred cubic lattices,
    H = -D Σ_i (Sᶻ_i)² - Σ_ij J_ij (Sᶻ_i Sᶻ_j + R S⁺_i S⁻_j) - h Σ_i Sᶻ_i,  D > 0.
The sum over ij counts both directions, so a nearest-neighbour bond has
    -2J [Sᶻ_i Sᶻ_j + R (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)].
The susceptibility to h, per spin, is expanded in J and D is treated exactly. The ratio R is
0, 1/2 or 1, from the Ising to the Heisenberg exchange.

Two calculations with D = 1:
  double series      in powers of β for five values of J. compare.py turns them into powers of
                     βJ and βD.
  fixed temperature  at βD = 1/2, 1 and 2, for a set of small J from which compare.py extracts
                     the powers of J.
"""
import json
import numpy as np
import glc

# Lattice vectors, and the number of neighbours z.
lattices = {"sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1], 6),
            "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1], 8),
            "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0], 12)}
Sz = glc.spin_components()[2]

def magnet(lattice, R, J):
    cell = glc.unit_cell(*lattices[lattice][:3])
    site = cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=1)
    model.set_onsite(site, -Sz**2)
    model.add_exchange(glc.neighbours(cell), [[-2*J*R, 0, 0], [0, -2*J*R, 0], [0, 0, -2*J]])
    return model

j_values = [-2, -1, 0, 1, 2]
betas = [0.5, 1, 2]
u_values = 0.66*np.polynomial.chebyshev.chebpts1(22)
data = {"j": j_values, "beta": betas, "zJ": u_values.tolist(),
        "double series": {}, "fixed temperature": {}}

for lattice, (*_, z) in lattices.items():
    for R in (0, 0.5, 1):
        # Double series, with J = j/8. The coefficient of β^p in χ/β is a polynomial of degree p
        # in J, and p goes to 4. The order counts two powers of β that belong to the field.
        chi = []
        for j in j_values:
            calc = glc.high_temperature(magnet(lattice, R, j/8), order=6, symmetry=True)
            calc.add_observable("Sz", glc.spin("z"))
            chi.append(calc.run().susceptibility("Sz").coefficients)
        data["double series"][f"{lattice},{R}"] = chi

        # Fixed temperature. A cluster of m sites first contributes at order J^(m-1), so
        # clusters of up to five sites give χ exactly through J⁴. The values of zJ are Chebyshev
        # points between -0.66 and 0.66, wide enough for J⁴ to stand out from rounding errors.
        chi = []
        for zJ in u_values:
            calc = glc.nlce(magnet(lattice, R, zJ/z), expansion=glc.cells(), order=5,
                            betas=betas, symmetry=True, arithmetic="double")
            calc.add_observable("Sz", glc.spin("z"))
            chi.append(calc.run(threads=8).susceptibility("Sz").at_order(5))
        data["fixed temperature"][f"{lattice},{R}"] = np.real(chi).tolist()

with open("result.json", "w") as f:
    json.dump(data, f)
