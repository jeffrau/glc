"""Xu et al., Phys. Rev. B 99, 144420 (2019), Figs. 7 and 8. Nd2Zr2O7.

XYZ model of dipolar-octupolar pseudospins 1/2 on the pyrochlore lattice, Eq. (2), in a field,
    H = Σ_<ij> [J̃x τ̃ˣ_i τ̃ˣ_j + J̃y τ̃ʸ_i τ̃ʸ_j + J̃z τ̃ᶻ_i τ̃ᶻ_j] - g_zz μ_B Σ_i (H·ẑ_i) τᶻ_i,
where ẑ_i is the local [111] axis. The moment is along τᶻ = τ̃ᶻ cosϑ + τ̃ˣ sinϑ, Eq. (5).
Numerical linked cluster expansion in tetrahedra. Order 0 is a single spin.
"""
import csv
import json
import numpy as np
import glc

J = [0.091, 0.014, -0.046]  # meV, J̃x, J̃y and J̃z, Eq. (10)
g_zz, theta = 5.0, 0.98     # Eq. (14)
k_B = 0.08617333262145      # meV/K
mu_B = 0.0578838180600      # meV/T

# Fields in tesla along [111] for the heat capacity.
fields = {"h0_4": 0, "h02_4": 0.2, "h05_4": 0.5, "h1_4": 1, "h2_4": 2}

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
bonds = glc.neighbours(cell)
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)  # local axes
moment = g_zz*np.array([np.sin(theta), 0, np.cos(theta)])  # in μ_B, from τ̃

# Evaluate at the temperatures (K) read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for name in ["chi_3", *fields]:
    T = sorted({float(row["x"]) for row in reference if row["model"] == name})
    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, (np.diag(J)/k_B).tolist())
    if name in fields:
        for spin, projection in zip(spins, z @ [1, 1, 1]/np.sqrt(3)):
            model.set_field(spin, (mu_B/k_B*fields[name]*projection*moment).tolist())

    # Double precision is much faster for the 8192 states of 13 spins at fourth order.
    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4 if name in fields else 3,
                    temperatures=T, arithmetic="double")
    if name == "chi_3":
        # Response of the moment along [100] to a weak field along [100].
        calc.add_observable("M", glc.spin(moment.tolist(), weights=(z @ [1, 0, 0]).tolist()))
        # μ_B²/K per spin, through three tetrahedra
        data[name] = {"T": T, "3": calc.run(threads=8).susceptibility("M").at_order(3)}
    else:
        # k_B per spin, with the Euler averages of the sums S_n through n tetrahedra,
        # (S2 + S3)/2 and (S2 + 2 S3 + S4)/4, Eqs. (E3) and (E4)
        heat = calc.run(threads=8).heat_capacity().euler(start=3)
        data[name] = {"T": T, "3": heat.at_order(3), "4": heat.at_order(4)}

with open("result.json", "w") as f:
    json.dump(data, f)
