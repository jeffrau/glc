"""Johnson and Wang, Phys. Rev. B 24, 5204 (1981), Tables I to IV and Eqs. (39) and (40).

Easy-plane ferromagnet of spins 1, Eq. (1),
    H = D Σ_i (Sᶻ_i)² - Σ_ij J_ij S_i·S_j - h Σ_i Sˣ_i,  D > 0.
The sum over ij counts both directions, so a nearest-neighbour bond has -2J S_i·S_j. The
paper calls the hard axis x and the field direction z. Here they are z and x. The
susceptibility to h and the specific heat, per spin, are expanded in J(0) = zJ, where z is
the number of neighbours, and D is treated exactly.

Three calculations with D = 1:
  double series      fcc lattice, in powers of β for seven values of J. compare.py turns
                     them into powers of βJ and βD.
  fixed temperature  six lattices at βD = 1/2, 1 and 2, for a set of small J from which
                     compare.py extracts the powers of J.
  zero temperature   the expansion in J about the state with every Sᶻ = 0.
"""
import json
from math import sqrt
import numpy as np
import glc

# Lattice vectors, and the number of neighbours z.
lattices = {
    "chain": ([[1]], 2),
    "square": ([[1, 0], [0, 1]], 4),
    "tr": ([[1, 0], [1/2, sqrt(3)/2]], 6),
    "sc": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 6),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], 8),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], 12),
}
Sz = glc.spin_components()[2]

def magnet(lattice, J):
    vectors, z = lattices[lattice]
    cell = glc.unit_cell(*vectors)
    site = cell.add_site([0]*len(vectors))
    model = glc.model(cell, spin=1)
    model.set_onsite(site, Sz**2)
    model.add_exchange(glc.neighbours(cell), -2*J)
    return model

# Double series, with J = j/8. The coefficient of β^p in χ/β or C is a polynomial of degree p
# in J, and p goes to 5. The order counts two powers of β that belong to the field.
double_series = {"j": list(range(-3, 4)), "chi": [], "energy": []}
for j in double_series["j"]:
    calc = glc.high_temperature(magnet("fcc", j/8), order=7, symmetry=True)
    calc.add_observable("Sx", glc.spin("x"))
    result = calc.run()
    double_series["chi"].append(result.susceptibility("Sx").coefficients)
    double_series["energy"].append(result.energy.coefficients)

# Fixed temperature. A cluster of m sites first contributes at order J^(m-1), so clusters of
# up to five sites give χ and C exactly through J⁴. The values of zJ are Chebyshev points
# between -span and span, wide enough for J⁴ to stand out from rounding errors.
betas = [0.5, 1, 2]
fixed_temperature = {}
for lattice, (_, z) in lattices.items():
    points, span = (22, 0.66) if lattice == "fcc" else (26, 0.42)
    couplings = span*np.polynomial.chebyshev.chebpts1(points)
    chi, heat = [], []
    for zJ in couplings:
        calc = glc.nlce(magnet(lattice, zJ/z), expansion=glc.cells(), order=5, betas=betas,
                        symmetry=True, arithmetic="double")
        calc.add_observable("Sx", glc.spin("x"))
        result = calc.run(threads=8)
        chi.append(result.susceptibility("Sx").at_order(5))
        heat.append(result.heat_capacity().at_order(5))
    fixed_temperature[lattice] = {"zJ": couplings.tolist(), "chi": np.real(chi).tolist(),
                                  "C": np.real(heat).tolist()}

# Zero temperature. GLC expands in the exchange, so zJ is set to one.
zero_temperature = {}
for lattice in ("fcc", "tr"):
    calc = glc.local_product(magnet(lattice, 1/lattices[lattice][1]), order=4, symmetry=True)
    calc.add_static_response(glc.spin("x"))
    zero_temperature[lattice] = calc.run().static_response().susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump({"double series": double_series, "beta": betas,
               "fixed temperature": fixed_temperature, "zero temperature": zero_temperature}, f)
