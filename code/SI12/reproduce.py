"""Papanicolaou and Spathis, Phys. Rev. B 52, 16001 (1995). Spin-1 planar chains.

Eqs. (2.1) to (2.5), with the field of Eq. (4.1),
    W = A Σ_n [(Sᶻ_n)² + ε (Sˣ_n)² - ε (Sʸ_n)²] - J Σ_n S_n·S_(n+1) + h·Σ_n S_n,
with A = 1 here. J > 0 is ferromagnetic. The paper expands in 1/α = J/A and treats the
single-ion terms exactly:
  ground state          energy, the two exciton branches and the response to a field along x
  high temperature      series in β for ε = 0 and the four values of α in the figures
  finite temperature    free energy, specific heat and susceptibilities for a set of small J,
                        from which compare.py extracts the powers of J
"""
import json
import numpy as np
import glc

Sx, Sy, Sz = glc.spin_components()

def chain(eps, J):
    model = glc.model()
    model.add_spin(1, onsite=Sz**2 + eps*(Sx**2 - Sy**2))
    model.add_exchange(glc.neighbours(model.cell), -J)
    return model

# Ground state, about the product of the states |m = 0>. GLC expands in the exchange, so J = 1.
# Eight momenta k/2π resolve the harmonics cos(lk) with l ≤ 3.
momenta = [[i/8] for i in range(8)]
ground_state = {}
for eps in (0, 0.125, 0.2, 0.25):
    calc = glc.local_product(chain(eps, 1), order=3)
    calc.add_excitations(levels="all")
    result = calc.run()
    # The branches ω₋ and ω₊ start at 1 - ε and 1 + ε. For ε = 0 they form one doublet.
    bands = [sorted(branch["energy"] for branch in band["branches"])
             for band in result.band_branches(momenta)]
    ground_state[eps] = {"energy": result.energy.coefficients, "bands": bands}

calc = glc.local_product(chain(0, 1), order=3)
calc.add_static_response(glc.spin("x"))
response = calc.run().static_response().susceptibility.coefficients

# High temperature. Order 3 gives the energy through β² and the specific heat through β³.
energy = {}
for alpha in (5, -5, -7.5, -10):
    result = glc.high_temperature(chain(0, 1/alpha), order=3).run()
    energy[alpha] = result.energy.coefficients

# Finite temperature. A cluster of m sites first contributes at order J^(m-1), so clusters of up
# to four sites are exact through J³. The values of J are Chebyshev points between -0.1 and 0.1.
temperatures = [i/40 for i in range(4, 81)]
couplings = 0.1*np.polynomial.chebyshev.chebpts1(24)
thermal = {}
for eps in (0, 0.2):
    data = {"log Z": [], "heat": [], "x": [], "y": [], "z": []}
    for J in couplings:
        calc = glc.nlce(chain(eps, J), expansion=glc.cells(), order=4, temperatures=temperatures)
        for axis in "xyz":
            calc.add_observable(axis, glc.spin(axis))
        result = calc.run()
        data["log Z"].append(np.real(result.log_partition().at_order(4)).tolist())
        data["heat"].append(np.real(result.heat_capacity().at_order(4)).tolist())
        for axis in "xyz":
            data[axis].append(np.real(result.susceptibility(axis).at_order(4)).tolist())
    thermal[eps] = data

with open("result.json", "w") as f:
    json.dump({"momenta": momenta, "ground state": ground_state, "response": response,
               "high temperature": energy, "T": temperatures, "J": couplings.tolist(),
               "thermal": thermal}, f)
